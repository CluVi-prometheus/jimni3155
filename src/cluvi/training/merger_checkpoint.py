"""Inspect saved merger tensors and optionally compare a reloaded adapter."""
import json
import math
import re
from pathlib import Path

from .lora_targets import is_vision, merger_parameters


def verify_merger_checkpoint(adapter_dir, targets, rank, reloaded_model=None):
    from safetensors import safe_open
    adapter_dir = Path(adapter_dir)
    config = json.loads((adapter_dir / "adapter_config.json").read_text())
    if config["r"] != rank:
        raise RuntimeError("Saved LoRA rank differs from training config")
    saved_targets = config["target_modules"]
    if isinstance(saved_targets, str):
        missing = [target for target in targets if not re.fullmatch(saved_targets, target)]
    else:
        missing = [target for target in targets if not any(
            target == saved or target.endswith("." + saved) for saved in saved_targets
        )]
    if missing:
        raise RuntimeError(f"Merger target modules are missing from adapter config: {missing}")
    live = (merger_parameters(reloaded_model, targets, rank, require_trainable=False)
            if reloaded_model is not None else None)
    report = {}
    with safe_open(str(adapter_dir / "adapter_model.safetensors"), framework="pt", device="cpu") as f:
        visual_keys = {key for key in f.keys() if is_vision(key)}
        for target, (in_features, out_features) in targets.items():
            for letter, shape in (("A", (rank, in_features)), ("B", (out_features, rank))):
                suffix = f"{target}.lora_{letter}.weight"
                keys = [key for key in visual_keys if (key == suffix or key.endswith("." + suffix))]
                if len(keys) != 1:
                    raise RuntimeError(f"Expected one checkpoint tensor for {suffix}: {keys}")
                tensor = f.get_tensor(keys[0])
                norm = float(tensor.float().norm().item())
                if tuple(tensor.shape) != shape or not math.isfinite(norm) or norm <= 0:
                    raise RuntimeError(f"Invalid checkpoint tensor {keys[0]}")
                if live is not None:
                    actual = live[target, letter].detach().cpu()
                    if not actual.equal(tensor.to(actual.dtype)):
                        raise RuntimeError(f"Reloaded tensor differs: {keys[0]}")
                report[keys[0]] = {"shape": list(shape), "norm": norm}
        if visual_keys - report.keys():
            raise RuntimeError(f"Unexpected vision tensors: {visual_keys - report.keys()}")
    return {"tensors": report, "reloaded": live is not None}
