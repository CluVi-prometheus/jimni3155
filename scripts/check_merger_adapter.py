"""Check a saved merger adapter; --reload also loads it on the target GPU."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cluvi.core.common import load_config
from cluvi.core.paths import repo_path
from cluvi.training.lora_targets import select_targets, verify_adapter_scope
from cluvi.training.merger_checkpoint import verify_merger_checkpoint


def check_coverage(directory, steps):
    coverage = json.loads((directory / "coverage.json").read_text())
    expected = dict(planned_steps=steps, completed_steps=steps, unique_success=steps,
                    missing_updates=0, unique_never_succeeded=0, unattempted=0)
    if any(coverage.get(k) != v for k, v in expected.items()):
        raise RuntimeError(f"Incomplete training coverage: {coverage}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--v0-adapter")
    parser.add_argument("--reload", action="store_true")
    parser.add_argument("--require-steps", type=int,
                        help="Require a completed merger run with this many planned updates")
    parser.add_argument("--require-coverage", action="store_true")
    args = parser.parse_args()
    if args.require_coverage and not args.require_steps:
        parser.error("--require-coverage needs --require-steps")
    adapter = repo_path(args.adapter)
    if args.require_steps is not None:
        status = json.loads((adapter.parent / "merger_run_status.json").read_text())
        if not (status["complete"] is True and
                status["completed_steps"] == status["planned_steps"] == args.require_steps):
            raise RuntimeError(f"Expected {args.require_steps} completed updates, got {status}")
    if args.require_coverage:
        check_coverage(adapter.parent, args.require_steps)
    targets = json.loads((adapter.parent / "merger_targets.json").read_text())
    config = load_config(args.config)
    if targets["rank"] != config["training"]["lora_r"]:
        raise RuntimeError("Merger rank differs from requested configuration")
    model = None
    if args.reload:
        from peft import PeftModel
        from cluvi.models.qwen25_vl import build_model
        base = build_model(config)
        language, merger = select_targets(base, train_merger=True)
        if {name: list(shape) for name, shape in merger.items()} != targets["targets"]:
            raise RuntimeError("Merger metadata differs from base model")
        model = PeftModel.from_pretrained(base, str(adapter))
        verify_adapter_scope(model, language + list(merger), training=False)
    report = verify_merger_checkpoint(adapter, targets["targets"], targets["rank"], model)
    if args.reload:
        report["verified_target_count"] = len(language) + len(merger)
    v0 = args.v0_adapter or config["training"].get("v0_adapter")
    if v0:
        from peft import LoraConfig
        from safetensors import safe_open
        from cluvi.training.progressive import check_language, verify_source
        source = verify_source(repo_path(v0), LoraConfig.from_pretrained(str(adapter)))
        with safe_open(str(source), framework="pt", device="cpu") as ref, safe_open(
            str(adapter / "adapter_model.safetensors"), framework="pt", device="cpu"
        ) as saved:
            if set(saved.keys()) != set(ref.keys()) | set(report["tensors"]):
                raise RuntimeError("V2 tensor set differs from V0 + merger")
            for key in ref.keys():
                if not saved.get_tensor(key).equal(ref.get_tensor(key)):
                    raise RuntimeError(f"V0 weight differs: {key}")
            report["verified_v0_tensors"] = len(ref.keys())
        if args.reload:
            check_language(model, language, source)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
