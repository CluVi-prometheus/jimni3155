import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from datasets import Dataset
from torch import nn

from cluvi.core.common import load_config
from cluvi.data.dataset import class_counts, load_split
from cluvi.evaluation.evaluate import score
from cluvi.training.progressive import initialize_continued
from cluvi.training.train import attach_adapters


class AmazonTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config("configs/amazon_v2_continued.yaml")
        self.cfg["data"].update(expected_rows={"train": 3, "validation": 3},
                                expected_sure={"train": 2, "validation": 2})
        self.rows = Dataset.from_dict(dict(
            row_id=[7, 1, 4], claude_unsure=[False, True, False],
            group6=["damage", "manufacturing", "damage"], group5=["physical_defect"] * 3,
            defect=["scratch", "print", "scratch"], visibility=["not_visible"] * 3,
            part_scope=["product"] * 3, part=["other"] * 3))

    def test_split_selection_and_metrics(self):
        with patch("cluvi.data.dataset.load_dataset", return_value=self.rows) as load:
            train = load_split(self.cfg, "train")
            self.assertEqual(list(train["row_id"]), [7, 4])
            self.assertEqual(class_counts(train)["group6"], {"damage": 2})
            val = load_split(self.cfg, "validation", text_only=True)
            load.assert_called_with(self.cfg["data"]["id"], "text_only", split="validation",
                                    revision=self.cfg["data"]["revision"])
            with self.assertRaises(ValueError):
                load_split(self.cfg, "test")
            self.assertEqual(load.call_count, 2)
        preds = [dict(row_id=i, prediction=dict(group6="damage", defect="scratch"))
                 for i in (4, 1, 7)]
        report = score(preds, val, "validation", report_sure=True)
        self.assertEqual(report["overall"]["group6"]["accuracy"], 2/3)
        self.assertEqual(report["overall"]["efficiency"]["n"], 3)
        self.assertEqual(set(report["claude_sure"]), {"group6", "group5", "defect"})
        for result in report["claude_sure"].values():
            self.assertEqual(result["n"], 2)
            self.assertEqual(result["macro_f1"], 1)
        with self.assertRaises(ValueError):
            score(preds[:2], val, "validation", report_sure=True)

    def test_cesamard_uses_full_and_reference_ids(self):
        cfg = load_config("configs/qlora_v11_merger_memory.yaml")
        rows = Dataset.from_dict({"row_id": list(range(102))})
        reference = {"validation": {"row_id": list(reversed(range(1, 101)))}}
        with patch("cluvi.data.dataset.load_dataset", return_value=rows) as load, \
                patch("datasets.load_dataset", return_value=reference):
            val = load_split(cfg, "validation", text_only=True)
            load.assert_called_once_with(cfg["data"]["id"], "text_only", split="full")
            self.assertEqual(list(val["row_id"]), list(range(1, 101)))

    def test_split_drift(self):
        for key, values in [("row_id", [1, 1, 4]), ("claude_unsure", [False, None, False]),
                            ("claude_unsure", [True, True, False])]:
            with self.subTest(key=key, values=values):
                rows = self.rows.remove_columns(key).add_column(key, values)
                with patch("cluvi.data.dataset.load_dataset", return_value=rows):
                    with self.assertRaises(ValueError):
                        load_split(self.cfg, "train")

    def test_continued_adapter(self):
        def build():
            base = nn.Module()
            base.prepare_inputs_for_generation = lambda **kwargs: kwargs
            base.model = nn.Module()
            base.model.q_proj = nn.Linear(2, 2)
            base.model.visual = nn.Module()
            base.model.visual.encoder = nn.Linear(2, 2)
            base.model.visual.merger = nn.Module()
            base.model.visual.merger.mlp = nn.Sequential(nn.Linear(2, 2), nn.ReLU(), nn.Linear(2, 3))
            return attach_adapters(base, self.cfg["training"])

        src, _, _ = build()
        with torch.no_grad():
            for p in src.parameters():
                if p.requires_grad:
                    p.uniform_()
        with tempfile.TemporaryDirectory() as tmp:
            src.save_pretrained(tmp)
            sha = hashlib.sha256((Path(tmp) / "adapter_model.safetensors").read_bytes()).hexdigest()
            model, lang, merger = build()
            with self.assertRaisesRegex(ValueError, "SHA256"):
                initialize_continued(model, lang, merger, tmp, "wrong")
            result = initialize_continued(model, lang, merger, tmp, sha)
            self.assertEqual(result["merger_tensors"], 4)
            self.assertEqual(result["language_tensors"], 2)
            for name, p in model.named_parameters():
                self.assertEqual(p.requires_grad, ".lora_" in name)
                if p.requires_grad:
                    self.assertTrue(torch.equal(p, dict(src.named_parameters())[name]))
