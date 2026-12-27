import unittest
from unittest.mock import patch

from scripts.amazon_stage2 import SOURCE, metrics, validate
from cluvi.core.common import load_config


class Stage2Tests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config("configs/amazon_v2_stage2.yaml")

    def test_only_continuation_settings_change(self):
        expected = load_config("configs/amazon_v2_continued.yaml")
        expected["training"].update(
            initial_adapter=str(SOURCE / "train/final"),
            initial_sha256="1221fcf6574623e8918900de648480e3b9411929c38c5cf2d2f6dc78af2f23e3",
            learning_rate=5e-6, output_dir="outputs/adapters/amazon-v2-stage2")
        self.assertEqual(expected, self.cfg)

    def test_reject_partial_sure(self):
        report = dict(split="validation", dataset_revision=self.cfg["data"]["revision"],
                      model_revision=self.cfg["model"]["revision"],
                      overall=dict(group6=dict(n=373), defect=dict(n=373)),
                      claude_sure=dict(group6=dict(n=213), defect=dict(n=212)))
        with patch("scripts.amazon_stage2.read", return_value=report):
            with self.assertRaisesRegex(ValueError, "validation metrics"):
                metrics("partial", self.cfg)

    def test_reject_prompt_drift(self):
        with patch("scripts.amazon_stage2.read", side_effect=[
                dict(config=self.cfg), {}, dict(config=self.cfg, prompt_hash="changed")]):
            with self.assertRaisesRegex(ValueError, "prompt mismatch"):
                validate(SOURCE, self.cfg)
