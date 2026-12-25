import unittest
from tempfile import TemporaryDirectory

import torch
from peft import LoraConfig, get_peft_model, PeftModel
from torch import nn

from cluvi.training.memory import chunked_loss, describe, retry_caps
from cluvi.training.progressive import check_language
from cluvi.training.lora_targets import select_targets
from types import SimpleNamespace


class MemoryTests(unittest.TestCase):
    def test_chunk_loss_and_gradients(self):
        head = nn.Linear(8, 23, bias=False).requires_grad_(False)
        x = torch.randn(13, 8, requires_grad=True)
        labels = torch.tensor([-100] * 6 + [1, 2, 3, 4, -100, 5, 6])
        pos = torch.where(labels[1:] != -100)[0]
        expected = nn.functional.cross_entropy(head(x[:-1]), labels[1:])
        actual = chunked_loss(head, x[pos], labels[pos + 1], 4)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, x)[0], torch.autograd.grad(expected, x)[0])

    def test_caps_and_grid(self):
        self.assertEqual(retry_caps(1000, 200, 5, .5), [500, 250, 200])
        with self.assertRaises(ValueError):
            retry_caps(1000, 200, 0, .5)
        processor = SimpleNamespace(image_processor=SimpleNamespace(merge_size=2, patch_size=14))
        batch = dict(input_ids=torch.ones(1, 40), labels=torch.ones(1, 40),
                     image_grid_thw=torch.tensor([[1, 4, 8], [1, 6, 8]]))
        info = describe(batch, processor)
        self.assertEqual(info["visual_tokens"], 20)
        self.assertEqual(info["processed_wh"], [(112, 56), (112, 84)])

    def test_combined_peft_state(self):
        def base():
            m = nn.Module()
            m.model = nn.Module()
            m.model.q_proj = nn.Linear(2, 2)
            m.model.visual = nn.Module()
            m.model.visual.merger = nn.Module()
            m.model.visual.merger.mlp = nn.Sequential(nn.Linear(1, 9471), nn.ReLU(), nn.Linear(9471, 1))
            return m

        from pathlib import Path
        from unittest.mock import patch
        from cluvi.training.progressive import initialize_progressive
        lang, merger = select_targets(base(), True)
        with TemporaryDirectory() as v0, TemporaryDirectory() as v2:
            initial = get_peft_model(base(), LoraConfig(r=16, lora_dropout=0.05, target_modules=lang, init_lora_weights=False))
            initial.save_pretrained(v0)
            source = Path(v0) / "adapter_model.safetensors"
            combined = get_peft_model(base(), LoraConfig(r=16, lora_dropout=0.05, target_modules=lang + list(merger)))
            with patch("cluvi.training.progressive.verify_source", return_value=source):
                initialize_progressive(combined, lang, merger, v0)
            self.assertEqual(sum(p.numel() for p in combined.parameters() if p.requires_grad), 303104)
            self.assertFalse(combined.base_model.model.model.q_proj.lora_dropout.default.training)
            self.assertTrue(combined.base_model.model.model.visual.merger.mlp[0].lora_dropout.default.training)
            check_language(combined, lang, source)
            combined.save_pretrained(v2)
            loaded = PeftModel.from_pretrained(base(), v2)
            check_language(loaded, lang, source)
            with torch.no_grad():
                loaded.base_model.model.model.q_proj.lora_A.default.weight.add_(1)
            with self.assertRaisesRegex(RuntimeError, "Changed"):
                check_language(loaded, lang, source)
