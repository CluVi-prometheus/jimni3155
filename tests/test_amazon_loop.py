"""Small CPU integration test for the actual single-epoch loop."""
from contextlib import ExitStack, nullcontext
import hashlib
import json
import signal
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from datasets import Dataset

from cluvi.training import train
from cluvi.core.common import load_config


class ToyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(2, 2)
        self.visual = nn.Module()
        self.visual.merger = nn.Module()
        self.visual.merger.mlp = nn.Sequential(nn.Linear(2, 2), nn.Identity(), nn.Linear(2, 2))

    def forward(self, **kwargs):
        return (self.q_proj(self.visual.merger.mlp(torch.ones(1, 4, 2))),)


def toy_model(*args, **kwargs):
    model = nn.Module()
    model.prepare_inputs_for_generation = lambda **kw: kw
    model.model = ToyBackbone()
    model.lm_head = nn.Linear(2, 3)
    model.device = torch.device("cpu")
    return model


class LoopTest(unittest.TestCase):
    def test_interrupt_during_retry(self):
        self.run_loop(4, interrupt=True)

    def test_sigterm_after_oom_without_update(self):
        self.run_loop(4, interrupt=True, terminate=True)

    def test_stage3_smoke_and_stress(self):
        for count in (3, 32):
            with self.subTest(count=count):
                self.run_loop(count, interrupt=False)

    def run_loop(self, count, interrupt, terminate=False):
        with tempfile.TemporaryDirectory() as d, ExitStack() as stack:
            cfg = load_config("configs/amazon_v2_continued.yaml" if interrupt else
                              "configs/amazon_v2_stage3.yaml")
            out = Path(d) / "run"
            source = Path(d) / "initial"
            tc = cfg["training"]
            tc.update(save_steps=2, offload_hidden=False, initial_adapter=str(source), output_dir=str(out))
            adapter, _, _ = train.attach_adapters(toy_model(), tc)
            adapter.save_pretrained(source)
            tc["initial_sha256"] = hashlib.sha256((source / "adapter_model.safetensors").read_bytes()).hexdigest()
            ids = list(range(1, count + 1))
            rows = Dataset.from_dict(dict(row_id=ids))
            processor = SimpleNamespace(image_processor=SimpleNamespace(merge_size=2, patch_size=14),
                                        save_pretrained=lambda *_: None)

            def collate(items, pixels=None):
                size = 40 if pixels else 70
                return dict(input_ids=torch.ones(1, 4, dtype=torch.long), labels=torch.tensor([[-100, 1, 2, 1]]),
                            row_id=items[0][0]["row_id"], image_grid_thw=torch.tensor([[1, size, size]]))

            retried = []
            main_rows = []
            handlers = {}
            def inject(update, batch, event, optimizer):
                if event["stage"] == "main":
                    main_rows.append(event["row_id"])
                if event["stage"] == "main" and (len(main_rows) == 1 if terminate else event["row_id"] in (1, 2)):
                    def update(batch, event):
                        event["phase"] = "backward"
                        raise torch.cuda.OutOfMemoryError("injected backward failure")
                if event["stage"] == "retry":
                    retried.append(event["row_id"])
                    if len(retried) == 2:
                        raise InterruptedError
                result = guarded(update, batch, event, optimizer)
                if terminate and len(main_rows) == 1:
                    torch.rand(1)
                    handlers[signal.SIGTERM](signal.SIGTERM, None)
                return result

            guarded = train.guarded_update
            for key, value in dict(load_config=lambda _: cfg, load_split=lambda *_: rows,
                                   class_counts=lambda _: {}, build_model=toy_model,
                                   build_processor=lambda _: processor, open_images=lambda *_: [],
                                   prepare_model_for_kbit_training=lambda model, **_: model,
                                   VisionCollator=lambda *_: collate, guarded_update=inject if interrupt else guarded).items():
                stack.enter_context(patch.object(train, key, value))
            stack.enter_context(patch("signal.signal", side_effect=handlers.__setitem__))
            stack.enter_context(patch("torch.autocast", return_value=nullcontext()))
            stack.enter_context(patch("torch.cuda.reset_peak_memory_stats"))
            if not interrupt:
                selection = Path(d) / "ids.json"
                selection.write_text(json.dumps(ids))
                args = ["--limit", "3", "--max-steps", "3"] if count == 3 else ["--row-ids", str(selection)]
                with patch("sys.argv", ["train", *args]):
                    train.main()
                from scripts.check_merger_adapter import check_coverage
                check_coverage(out, count)
                return
            with patch("sys.argv", ["train"]), self.assertRaises(SystemExit if terminate else InterruptedError):
                train.main()
            if terminate:
                initial = torch.load(out / "checkpoint-0/training.pt", weights_only=True)
                saved = torch.load(out / "checkpoint-0-g1/training.pt", weights_only=True)
                self.assertEqual(initial["progress"]["cursor"], 0)
                self.assertEqual(saved["progress"]["cursor"], 1)
                self.assertEqual(saved["progress"]["completed"], [])
                self.assertEqual(saved["progress"]["retry"][0][0], main_rows[0])
                self.assertFalse(torch.equal(initial["rng"]["torch"], saved["rng"]["torch"]))
            with patch("sys.argv", ["train", "--resume"]):
                train.main()
            loss = [json.loads(line) for line in (out / "loss.jsonl").read_text().splitlines()]
            self.assertEqual(sorted(r["row_id"] for r in loss), [1, 2, 3, 4])
            self.assertEqual([r["step"] for r in loss], [1, 2, 3, 4])
            if terminate:
                self.assertEqual(sorted(main_rows), ids)
                self.assertEqual(retried, [main_rows[0]])
            else:
                self.assertEqual([r["stage"] for r in loss], ["main", "main", "retry", "retry"])
            self.assertEqual(json.loads((out / "coverage.json").read_text())["missing_updates"], 0)
