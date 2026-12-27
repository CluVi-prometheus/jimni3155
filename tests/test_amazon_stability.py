import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from torch import nn

from cluvi.training.lora_targets import select_targets
from cluvi.training.memory import guarded_update, retry_caps, smaller_batches
from cluvi.training.resume import (LOGS, latest_checkpoint, restore_checkpoint,
                                   save_checkpoint, validate_progress)
from cluvi.training.train import VisionCollator
from scripts.check_merger_adapter import check_coverage


class RecoveryTests(unittest.TestCase):
    def test_cuda_oom_cleanup_and_state(self):
        p = nn.Parameter(torch.ones(1))
        opt = torch.optim.AdamW([p])
        schedule = torch.optim.lr_scheduler.StepLR(opt, 1)
        for phase in ("forward", "backward", "optimizer"):
            def fail(batch, event):
                event["phase"] = phase
                p.grad = torch.ones_like(p)
                raise torch.cuda.OutOfMemoryError("injected")

            event = {}
            with patch("torch.cuda.empty_cache") as clear:
                self.assertIsNone(guarded_update(fail, None, event, opt))
                clear.assert_called_once()
            self.assertEqual(event["fatal"], phase == "optimizer")
            self.assertIsNone(p.grad)
            self.assertEqual(schedule.last_epoch, 0)
            self.assertFalse(opt.state)
        def fail_other(*_):
            raise RuntimeError("unrelated")

        with self.assertRaisesRegex(RuntimeError, "unrelated"):
            guarded_update(fail_other, None, {}, opt)

    def test_retry_floor_and_duplicate_grids(self):
        caps = retry_caps(1003520, 200704, 5, 0.7)
        self.assertEqual(caps[-1], 200704)
        def info(size, tokens):
            return dict(processed_wh=[(size, size)], image_count=1, visual_tokens=tokens)

        skipped = []
        original = info(100, 10)
        profiles = [original, info(99, 10), info(85, 8), info(85, 8), info(70, 6)]
        item = object()
        def collate(examples, pixels):
            self.assertEqual(examples, [item])
            return pixels["max_pixels"]
        with patch("cluvi.training.memory.describe", side_effect=profiles):
            attempts = list(smaller_batches(item, original, caps, 200704, collate, None, skipped))
        self.assertEqual([a[0] for a in attempts], [caps[2], 200704])
        self.assertEqual(len(skipped), 3)

    def test_long_sequence_is_not_truncated(self):
        class Processor:
            def apply_chat_template(self, *args, **kwargs):
                return "text"

            def __call__(self, **kwargs):
                if kwargs["truncation"] is not False:
                    raise AssertionError("truncation enabled")
                return {"input_ids": torch.arange(next(lengths))[None, :]}

        with patch("cluvi.training.train.process_vision_info", return_value=([], None)), \
                patch("cluvi.training.train.image_sizes", return_value=[]):
            collate = VisionCollator(Processor(), 8192)
            lengths = iter([8100, 8193])
            with self.assertRaisesRegex(ValueError, "answer=93"):
                collate([({"row_id": 9}, [])])
            lengths = iter([8100, 8192])
            batch = collate([({"row_id": 9}, [])])
            self.assertEqual(int((batch["labels"] != -100).sum()), 92)

    def test_coverage_rejects_partial_success(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            data = dict(planned_steps=6537, completed_steps=6537, unique_success=6537,
                        missing_updates=0, unique_never_succeeded=0, unattempted=0)
            for k in data:
                (path / "coverage.json").write_text(json.dumps({**data, k: data[k] + 1}))
                with self.assertRaises(RuntimeError):
                    check_coverage(path, 6537)


class ResumeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in LOGS:
            (self.root / name).touch()
        self.identity = dict(row_ids=[1, 2, 3, 4], config={"lr": 1e-5},
                             dataset_revision="a", initial_sha256="b")
        self.progress = dict(epoch=1, order=[3, 1, 4, 2], cursor=3, completed=[1],
                             retry=[(3, {"visual_tokens": 42}, {}), (4, {}, {})], failed=[])
        self.build()
        self.update()
        (self.root / "loss.jsonl").write_text('{"row_id": 1}\n')
        save_checkpoint(self.root, self.model, self.opt, self.schedule, self.identity, self.progress)

    def build(self):
        base = nn.Module()
        base.model = nn.Module()
        base.model.q_proj = nn.Linear(2, 2)
        base.model.visual = nn.Module()
        base.model.visual.merger = nn.Module()
        base.model.visual.merger.mlp = nn.Sequential(nn.Linear(2, 2), nn.ReLU(), nn.Linear(2, 3))
        self.lang, self.merger = select_targets(base, True)
        self.model = get_peft_model(base, LoraConfig(r=2, target_modules=self.lang + list(self.merger)))
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.params, lr=0.01)
        self.schedule = torch.optim.lr_scheduler.StepLR(self.opt, 1, gamma=.9)

    def update(self):
        for p in self.params:
            p.grad = torch.randn_like(p) * random.random() + np.random.random()
        self.opt.step()
        self.schedule.step()
        self.opt.zero_grad(set_to_none=True)

    def restore(self, identity):
        return restore_checkpoint(self.root, self.model, self.opt, self.schedule, identity,
                                  self.lang, self.merger)

    def test_interrupted_save_and_exact_replay(self):
        self.update()
        expected = [p.detach().clone() for p in self.params]
        (self.root / "loss.jsonl").write_text('{"row_id": 1}\n{"row_id": 2}\n')
        with patch("torch.save", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                save_checkpoint(self.root, self.model, self.opt, self.schedule, self.identity,
                                {**self.progress, "cursor": 4, "completed": [1, 2]})
        self.assertEqual(latest_checkpoint(self.root).name, "checkpoint-1")
        self.build()
        restored = self.restore(self.identity)
        self.assertEqual(restored, self.progress)
        self.assertEqual(len((self.root / "loss.jsonl").read_text().splitlines()), 1)
        remaining = restored["order"][restored["cursor"]:] + [r for r, _, _ in restored["retry"]]
        self.assertEqual(remaining, [2, 3, 4])
        self.update()
        self.assertEqual(self.schedule.last_epoch, 2)
        for actual, wanted in zip(self.params, expected):
            self.assertTrue(torch.equal(actual, wanted))

    def test_same_step_generation_and_corrupt_fallback(self):
        legacy = latest_checkpoint(self.root)
        original = (legacy / "manifest.json").read_bytes()
        for generation in range(1, 12):
            random.random()
            save_checkpoint(self.root, self.model, self.opt, self.schedule, self.identity,
                            {**self.progress, "counts": {"attempt": generation}})
        self.assertEqual(latest_checkpoint(self.root).name, "checkpoint-1-g11")
        (self.root / "checkpoint-1-g11" / "training.pt").write_bytes(b"bad")
        (self.root / "checkpoint-1-g12").mkdir()
        with self.assertWarnsRegex(RuntimeWarning, "corrupt"):
            restored = self.restore(self.identity)
        self.assertEqual(restored["counts"], {"attempt": 10})
        self.assertEqual((legacy / "manifest.json").read_bytes(), original)

    def test_refuse_mismatch_and_corruption(self):
        for key in ("dataset_revision", "config", "initial_sha256", "row_ids"):
            with self.assertRaisesRegex(ValueError, "differ"):
                self.restore({**self.identity, key: "changed"})
        with self.assertRaises(ValueError):
            validate_progress({**self.progress, "completed": [3]}, self.identity["row_ids"], 1)
        (latest_checkpoint(self.root) / "training.pt").write_bytes(b"interrupted")
        with self.assertWarns(RuntimeWarning), self.assertRaisesRegex(ValueError, "corrupt"):
            self.restore(self.identity)
