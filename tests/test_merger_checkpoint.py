import json
import tempfile
import unittest
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch import nn

from cluvi.training.lora_targets import check_first_merger_update, select_targets, verify_adapter_scope
from cluvi.training.merger_checkpoint import verify_merger_checkpoint


def tiny_base():
    base = nn.Module()
    base.model = nn.Module()
    base.model.q_proj = nn.Linear(2, 2)
    base.model.visual = nn.Module()
    base.model.visual.merger = nn.Module()
    base.model.visual.merger.mlp = nn.Sequential(nn.Linear(2, 2), nn.ReLU(), nn.Linear(2, 3))
    return base


class CheckpointTests(unittest.TestCase):
    def test_update_requires_change(self):
        weight = torch.ones(2)
        params = {("layer", "B"): weight}
        before = {"layer": weight.clone()}
        with self.assertRaises(RuntimeError):
            check_first_merger_update(params, before)
        weight[0] += 1
        self.assertEqual(check_first_merger_update(params, before)[1]["layer"], 1)

    def test_suffix_reload(self):
        base = tiny_base()
        language, merger = select_targets(base, True)
        names = language + list(merger)
        model = get_peft_model(base, LoraConfig(r=1, target_modules=names, init_lora_weights=False))
        verify_adapter_scope(model, names, training=True)
        with tempfile.TemporaryDirectory() as tmp:
            model.save_pretrained(tmp)
            path = Path(tmp) / "adapter_config.json"
            config = json.loads(path.read_text())
            for targets in (names, r".*\.(q_proj|mlp\.[02])", ["q_proj", "mlp.0", "mlp.2"]):
                config["target_modules"] = targets
                path.write_text(json.dumps(config))
                loaded = PeftModel.from_pretrained(tiny_base(), tmp)
                verify_adapter_scope(loaded, names, training=False)
                report = verify_merger_checkpoint(tmp, merger, 1, loaded)
                self.assertEqual(len(report["tensors"]), 4)
                self.assertTrue(report["reloaded"])
            with torch.no_grad():
                loaded.base_model.model.model.visual.merger.mlp[0].lora_B.default.weight.zero_()
            with self.assertRaisesRegex(RuntimeError, "Reloaded tensor differs"):
                verify_merger_checkpoint(tmp, merger, 1, loaded)
            extra = tiny_base()
            extra.model.mlp = nn.Sequential(nn.Linear(2, 2))
            with self.assertWarnsRegex(UserWarning, "missing adapter keys"):
                expanded = PeftModel.from_pretrained(extra, tmp)
            with self.assertRaisesRegex(RuntimeError, "Adapter scope mismatch"):
                verify_adapter_scope(expanded, names, training=False)
            config["target_modules"] = ["lp.0", "mlp.2"]
            path.write_text(json.dumps(config))
            with self.assertRaisesRegex(RuntimeError, "missing"):
                verify_merger_checkpoint(tmp, merger, 1)
