"""Explicit language and Qwen2.5-VL merger adapter targets."""
import math

LANGUAGE_PROJECTIONS = {
    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
}


def is_vision(name):
    return bool({"visual", "vision_tower"} & set(name.split(".")))


def is_merger(name):
    parts = name.split(".")
    return any(a in {"visual", "vision_tower"} and b == "merger"
               for a, b in zip(parts, parts[1:]))


def select_targets(model, train_merger=False):
    """Keep the original language selection; opt in only the two merger linears."""
    if not isinstance(train_merger, bool):
        raise ValueError("training.train_merger must be true or false")
    modules = list(model.named_modules())
    language = [name for name, _ in modules
                if name.split(".")[-1] in LANGUAGE_PROJECTIONS and not is_vision(name)]
    if not language:
        raise RuntimeError("No language projections found")
    merger = {}
    if train_merger:
        for name, module in modules:
            if is_merger(name) and hasattr(module, "in_features") and hasattr(module, "out_features"):
                merger[name] = (int(module.in_features), int(module.out_features))
        if set(merger) != {"model.visual.merger.mlp.0", "model.visual.merger.mlp.2"}:
            raise RuntimeError(
                f"Expected two Qwen2.5-VL merger linear modules, found {merger}; "
                "inspect named_modules() before training"
            )
    return language, merger


def verify_adapter_scope(model, targets, training):
    """Check the default PEFT adapter after suffix expansion."""
    expected = {f"base_model.model.{name}.lora_{letter}.default.weight"
                for name in targets for letter in "AB"}
    actual = {name for name, p in model.named_parameters()
              if ".lora_" in name or p.requires_grad}
    if actual != expected:
        raise RuntimeError(f"Adapter scope mismatch: missing={expected - actual}, extra={actual - expected}")
    if training and any(not p.requires_grad for n, p in model.named_parameters() if n in expected):
        raise RuntimeError("Frozen LoRA weights during training")


def merger_parameters(model, targets, rank, require_trainable=True):
    """Return merger A/B parameters, ensuring no other visual parameters train."""
    found = {}
    for name, param in model.named_parameters():
        if require_trainable and is_vision(name) and param.requires_grad:
            if not is_merger(name) or not any(f".lora_{letter}." in name for letter in "AB"):
                raise RuntimeError(f"Unexpected trainable vision parameter: {name}")
        if not is_merger(name):
            continue
        for letter in "AB":
            marker = f".lora_{letter}."
            if marker not in name:
                continue
            module_name = name.split(marker, 1)[0]
            matches = [target for target in targets
                       if module_name == target or module_name.endswith("." + target)]
            if len(matches) != 1:
                raise RuntimeError(f"Unexpected merger adapter: {name}")
            target = matches[0]
            key = (target, letter)
            if key in found:
                raise RuntimeError(f"Multiple adapter parameters for {key}")
            in_features, out_features = targets[target]
            expected_shape = (rank, in_features) if letter == "A" else (out_features, rank)
            if tuple(param.shape) != expected_shape or (require_trainable and not param.requires_grad):
                raise RuntimeError(f"Incorrect shape or frozen merger LoRA parameter: {name}")
            found[key] = param
    expected = {(target, letter) for target in targets for letter in "AB"}
    if set(found) != expected:
        raise RuntimeError(f"Missing merger LoRA parameters: {expected - set(found)}")
    return found


def check_first_merger_gradients(parameters):
    """B is zero-initialized; A may legitimately have zero gradient on step 1."""
    norms = {}
    for (name, letter), param in parameters.items():
        if letter != "B":
            continue
        if param.grad is None:
            raise RuntimeError(f"No gradient for {name}.lora_B (check visual no_grad)")
        norm = float(param.grad.detach().float().norm().item())
        if not math.isfinite(norm) or norm <= 0:
            raise RuntimeError(f"Invalid first merger gradient for {name}.lora_B: {norm}")
        norms[name] = norm
    return norms


def check_first_merger_update(parameters, before):
    deltas = {}
    norms = {}
    for (name, letter), param in parameters.items():
        if letter != "B":
            continue
        norm = float(param.detach().float().norm().item())
        delta = float((param.detach().float() - before[name].float()).norm().item())
        deltas[name] = delta
        if not all(math.isfinite(x) and x > 0 for x in (norm, delta)):
            raise RuntimeError(f"Invalid merger update for {name}.lora_B: norm={norm}, delta={delta}")
        norms[name] = norm
    return norms, deltas
