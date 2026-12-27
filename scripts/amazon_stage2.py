"""Validate Stage 1 provenance before reusing stress IDs and validation metrics."""
import argparse
import json
from pathlib import Path

from cluvi.core.common import fingerprint, load_config
from cluvi.prompts.builder import PROMPT

SOURCE = Path("outputs/adapters/amazon-preflight.IuPAxtru")


STAGE2 = Path("outputs/adapters/amazon-stage2.5SeGFr8i")


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)


def validate(work, cfg, stage=2):
    source = SOURCE if stage == 2 else STAGE2
    old = read(source / "preflight.json")
    new = read(work / "preflight.json")
    run = read(source / "train/run_config.json")
    run["config"]["training"]["output_dir"] = old["config"]["training"]["output_dir"]
    if run["config"] != old["config"] or run["prompt_hash"] != fingerprint(PROMPT.read_text()):
        raise ValueError("Previous stage configuration or prompt mismatch")
    expected = run["config"]
    expected["training"].update(initial_adapter=str(source / "train/final"),
                                initial_sha256=cfg["training"]["initial_sha256"],
                                learning_rate=5e-6 if stage == 2 else 2.5e-6,
                                output_dir=f"outputs/adapters/amazon-v2-stage{stage}")
    if cfg != expected or new["config"] != cfg:
        raise ValueError("Unexpected continuation configuration")
    if new["initial_adapter"] != dict(verified=True, language_tensors=392, merger_tensors=4,
                                      sha256=cfg["training"]["initial_sha256"]):
        raise ValueError("Expected 396 verified initial tensors")
    if (new["text_only"] or new["length_screen"]["screened"] != 6537
            or new["train"]["row_ids"] != run["row_ids"]
            or any(new[k] != old[k] for k in ("train", "validation", "length_screen", "text_only"))):
        raise ValueError("Preflight differs from previous stage")
    selection = read(source / "stress_selection.json")
    ids = read(source / "stress_ids.json")
    if (selection["config"] != old["config"] or len(set(ids)) != 32
            or ids != [p["row_id"] for p in selection["selected"]]
            or not set(ids) <= set(run["row_ids"])):
        raise ValueError("Invalid previous stress selection")
    selection["config"] = cfg
    selection["reused_from"] = str(source)
    return selection, ids


def metrics(path, cfg, full=False):
    report = read(path)
    overall, sure = report["overall"], report["claude_sure"]
    if (report["split"] != "validation" or report["dataset_revision"] != cfg["data"]["revision"]
            or report["model_revision"] != cfg["model"]["revision"]
            or any(group[field]["n"] != count for group, count in ((overall, 373), (sure, 213))
                   for field in ("group6", "defect"))):
        raise ValueError(f"Incompatible validation metrics in {path}")
    if full:
        return report
    return dict(sure_group6_macro_f1=sure["group6"]["macro_f1"],
                sure_defect_macro_f1=sure["defect"]["macro_f1"],
                overall_mean_iou=overall["grounding"]["mean_iou"],
                grounding_n=overall["grounding"]["n"], efficiency=overall["efficiency"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "validate", "compare"])
    parser.add_argument("work", type=Path)
    parser.add_argument("config")
    parser.add_argument("--stage", type=int, choices=[2, 3], default=2)
    args = parser.parse_args()
    work = args.work
    cfg = load_config(args.config)
    stage = args.stage
    if stage == 3:
        previous = load_config("configs/amazon_v2_stage2.yaml")
        prior_selection, prior_ids = validate(STAGE2, previous)
        if (read(STAGE2 / "stress_selection.json") != prior_selection
                or read(STAGE2 / "stress_ids.json") != prior_ids):
            raise ValueError("Stage 2 stress selection changed")
    selection, ids = validate(work, cfg, stage)
    results = dict(baseline=metrics(SOURCE / "baseline/metrics.json", cfg, stage == 3),
                   stage1=metrics(SOURCE / "continued/metrics.json", cfg, stage == 3))
    if stage == 3:
        results["stage2"] = metrics(STAGE2 / "continued/metrics.json", cfg, full=True)
    if args.action == "prepare":
        write(work / "stress_selection.json", selection)
        write(work / "stress_ids.json", ids)
    elif (read(work / "stress_selection.json") != selection or read(work / "stress_ids.json") != ids):
        raise ValueError("Stress selection changed")
    if args.action == "compare":
        results[f"stage{stage}"] = metrics(work / "continued/metrics.json", cfg, stage == 3)
        summary = dict(split="validation", n=373, sure_n=213, additional_updates=6537,
                       cumulative_updates=6537 * stage, results=results)
        write(work / "comparison.json", summary)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
