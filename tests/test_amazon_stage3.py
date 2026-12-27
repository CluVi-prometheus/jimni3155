import unittest
from unittest.mock import patch

from cluvi.core.common import load_config
from scripts import amazon_stage2 as pipeline


class Stage3Tests(unittest.TestCase):
    config = "configs/amazon_v2_stage3.yaml"

    def test_continuation(self):
        expected = load_config("configs/amazon_v2_stage2.yaml")
        expected["training"].update(
            initial_adapter="outputs/adapters/amazon-stage2.5SeGFr8i/train/final",
            initial_sha256="0550fa194f6171723decbde17de1c8b31e69e9b2dae029b7dfeb085243aba816",
            learning_rate=2.5e-6, output_dir="outputs/adapters/amazon-v2-stage3")
        self.assertEqual(load_config(self.config), expected)

    def test_full_comparison(self):
        cfg = load_config(self.config)

        def read(path):
            if path.name != "metrics.json":
                return []
            return dict(split="validation", model_revision=cfg["model"]["revision"],
                        dataset_revision=cfg["data"]["revision"], origin=str(path),
                        overall=dict(group6=dict(n=373), defect=dict(n=373)),
                        claude_sure=dict(group6=dict(n=213), defect=dict(n=213)))

        with patch("sys.argv", ["script", "compare", "work", self.config, "--stage", "3"]), \
                patch.object(pipeline, "validate", return_value=([], [])), \
                patch.object(pipeline, "read", side_effect=read), \
                patch.object(pipeline, "write") as write, patch("builtins.print"):
            pipeline.main()
        summary = write.call_args.args[1]
        self.assertEqual(summary["cumulative_updates"], 19611)
        results = summary["results"]
        self.assertEqual(list(results), ["baseline", "stage1", "stage2", "stage3"])
        self.assertEqual(len({report["origin"] for report in results.values()}), 4)
