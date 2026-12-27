"""Initialize frozen-language V2 or continue training a complete adapter."""
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open

from .lora_targets import is_merger, verify_adapter_scope

V0_SHA = "74af8ca602c093a0eb6aafe4fee00c517781eaa836e35e36afee4aa8d6d3e5f0"


def verify_source(directory, config, expected_sha=V0_SHA):
    path = Path(directory)
    saved = json.loads((path / "adapter_config.json").read_text())
    for key in ("r", "lora_alpha", "lora_dropout", "bias", "task_type", "use_rslora",
                "use_dora", "rank_pattern", "alpha_pattern", "fan_in_fan_out"):
        if saved.get(key, False) != getattr(config, key) and (saved.get(key) or getattr(config, key)):
            raise ValueError(f"Incompatible source adapter {key}")
    weights = path / "adapter_model.safetensors"
    with weights.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected_sha:
            raise ValueError("Source adapter SHA256 mismatch")
    return weights


@torch.no_grad()
def initialize_continued(model, language, merger, directory, expected_sha):
    """Copy a complete adapter into explicitly selected, trainable PEFT targets."""
    names = language + list(merger)
    verify_adapter_scope(model, names, training=True)
    weights = verify_source(directory, model.peft_config["default"], expected_sha)
    params = dict(model.named_parameters())
    expected = {f"base_model.model.{name}.lora_{letter}.weight"
                for name in names for letter in "AB"}
    with safe_open(str(weights), framework="pt", device="cpu") as source:
        if set(source.keys()) != expected:
            raise RuntimeError("Initial adapter tensor names differ from language + merger targets")
        for key in sorted(expected):
            param = params[key.removesuffix(".weight") + ".default.weight"]
            original = source.get_tensor(key)
            if param.shape != original.shape or not torch.isfinite(original).all():
                raise RuntimeError(f"Invalid source tensor: {key}")
            param.copy_(original)
            if not torch.equal(param.cpu(), original):
                raise RuntimeError(f"Initial adapter tensor differs: {key}")
    return {"sha256": expected_sha, "language_tensors": 2 * len(language),
            "merger_tensors": 2 * len(merger), "verified": True}


@torch.no_grad()
def check_language(model, language, weights, initialize=False):
    params = dict(model.named_parameters())
    with safe_open(str(weights), framework="pt", device="cpu") as source:
        expected = {f"base_model.model.{n}.lora_{letter}.weight" for n in language for letter in "AB"}
        if set(source.keys()) != expected:
            raise RuntimeError("V0 tensor names differ from language targets")
        for key in sorted(expected):
            param = params[key.removesuffix(".weight") + ".default.weight"]
            original = source.get_tensor(key)
            if initialize:
                param.copy_(original)
                param.requires_grad_(False)
            if param.requires_grad or not torch.equal(param.cpu(), original):
                raise RuntimeError(f"Changed or trainable V0 tensor: {key}")


def initialize_progressive(model, language, merger, directory):
    verify_adapter_scope(model, language + list(merger), training=True)
    weights = verify_source(directory, model.peft_config["default"])
    check_language(model, language, weights, initialize=True)
    # Keep the frozen adapter in inference mode even during merger training.
    for name, module in model.named_modules():
        if ".lora_dropout." in name and not is_merger(name):
            module.eval()
    for name, param in model.named_parameters():
        if is_merger(name) and ".lora_B." in name and torch.count_nonzero(param).item():
            raise RuntimeError("Merger must initially contribute zero")
    if sum(p.numel() for p in model.parameters() if p.requires_grad) != 303104:
        raise RuntimeError("Expected exactly 303104 trainable merger parameters")
    return weights
