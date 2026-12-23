"""Lightweight tests that also run without torch or GPU."""
import unittest
from types import SimpleNamespace as NS

from cluvi.training.lora_targets import (
    select_targets, merger_parameters, check_first_merger_gradients,
)


class FakeModel:
    def __init__(self, modules=(), parameters=()):
        self.modules = modules
        self.parameters = parameters

    def named_modules(self):
        return iter(self.modules)

    def named_parameters(self):
        return iter(self.parameters)


class FakeTensor:
    def __init__(self, value, shape=(1,), requires_grad=True, grad=None):
        self.value = value
        self.shape = shape
        self.requires_grad = requires_grad
        self.grad = grad

    def detach(self):
        return self

    def float(self):
        return self

    def norm(self):
        return self

    def item(self):
        return self.value


class MergerTargetTests(unittest.TestCase):
    def setUp(self):
        m = "model.visual.merger.mlp"
        self.modules = [
            ("model.language_model.layers.0.self_attn.q_proj", NS()),
            ("model.visual.blocks.0.attn.q_proj", NS()),
            (m + ".0", NS(in_features=5120, out_features=5120)),
            (m + ".2", NS(in_features=5120, out_features=3584)),
            ("other.merger.linear", NS(in_features=4, out_features=4)),
        ]
        self.model = FakeModel(self.modules)

    def test_baseline_selection_unchanged(self):
        language, merger = select_targets(self.model)
        self.assertEqual(language, [self.modules[0][0]])
        self.assertEqual(merger, {})

    def test_merger_only_two_linear_targets(self):
        language, merger = select_targets(self.model, True)
        self.assertEqual(set(merger), {self.modules[2][0], self.modules[3][0]})
        self.assertEqual(language, [self.modules[0][0]])
        self.assertEqual(sum(16 * (i + o) for i, o in merger.values()), 303104)

    def test_wrong_architecture_fails(self):
        with self.assertRaises(RuntimeError):
            select_targets(FakeModel(self.modules[:3]), True)
        with self.assertRaises(ValueError):
            select_targets(self.model, "false")

    def test_trainable_and_gradient_guards(self):
        _, targets = select_targets(self.model, True)
        params = []
        for name, (i, o) in targets.items():
            for letter, shape in [("A", (16, i)), ("B", (o, 16))]:
                params.append((f"base_model.model.{name}.lora_{letter}.default.weight",
                               FakeTensor(1, shape, grad=FakeTensor(1))))
        found = merger_parameters(FakeModel(parameters=params), targets, 16)
        self.assertEqual(len(found), 4)
        self.assertEqual(len(check_first_merger_gradients(found)), 2)
        first_b = next(p for (_, letter), p in found.items() if letter == "B")
        first_b.grad = None
        with self.assertRaises(RuntimeError):
            check_first_merger_gradients(found)
        first_b.grad = FakeTensor(0)
        with self.assertRaises(RuntimeError):
            check_first_merger_gradients(found)
        first_b.grad = FakeTensor(float("nan"))
        with self.assertRaises(RuntimeError):
            check_first_merger_gradients(found)
        first_b.requires_grad = False
        with self.assertRaises(RuntimeError):
            merger_parameters(FakeModel(parameters=params), targets, 16)

    def test_reject_unexpected_trainable_vision_weights(self):
        _, targets = select_targets(self.model, True)
        with self.assertRaises(RuntimeError):
            merger_parameters(
                FakeModel(parameters=[("model.visual.blocks.0.attn.q_proj.weight", FakeTensor(1))]),
                targets, 16,
            )


if __name__ == "__main__":
    unittest.main()
