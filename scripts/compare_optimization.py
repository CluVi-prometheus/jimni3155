# Resolve project resources independently of the caller's working directory.
import sys as _sys
from pathlib import Path as _BootstrapPath
_sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[1] / "src"))
from cluvi.core.paths import repo_path, cache_root, resource

import json
from pathlib import Path
from statistics import mean, stdev

pred_root = repo_path("outputs/preds")
eval_root = repo_path("outputs/eval")

metrics = [
    ("Scope", "part_scope", "macro_f1"),
    ("Part", "part", "macro_f1"),
    ("Group6", "group6", "macro_f1"),
    ("Group5", "group5", "macro_f1"),
    ("Fine", "defect", "macro_f1"),
    ("Visibility", "visibility", "macro_f1"),
    ("Mean IoU", "grounding", "mean_iou"),
    ("IoU@0.5", "grounding", "iou_at_0_5"),
    ("Pointing", "grounding", "pointing_accuracy"),
    ("Prefill", "efficiency", "prefill_ms"),
    ("E2E", "efficiency", "e2e_ms"),
    ("VRAM", "efficiency", "peak_vram_gb"),
]


def load_rows(name):
    path = pred_root / f"{name}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


full = load_rows("qlora_hawk100_validation")
full_ids = [str(r["row_id"]) for r in full]
full_tokens = sum(r["visual_tokens_input"] for r in full)


def load_result(name):
    path = eval_root / f"{name}.json"

    if not path.exists():
        return None

    result = json.loads(path.read_text())["overall"]
    rows = load_rows(name)

    assert len(rows) == 100
    assert [str(r["row_id"]) for r in rows] == full_ids

    values = {
        label: result[section][key]
        for label, section, key in metrics
    }

    values["Retention"] = (
        100 * sum(r["visual_tokens_kept"] for r in rows)
        / full_tokens
    )

    return values


experiments = {
    "Full": ["qlora_hawk100_validation"],
}

for ratio in (75, 50, 25):
    experiments[f"HAWK{ratio}"] = [
        f"qlora_hawk{ratio}_validation"
    ]

    experiments[f"Res{ratio}"] = [
        f"qlora_resolution{ratio}_validation"
    ]

    experiments[f"Random{ratio}"] = [
        f"qlora_random{ratio}_s{s}_validation"
        for s in (42, 43, 44)
    ]

results = {}

for name, runs in experiments.items():
    values = [load_result(run) for run in runs]

    if any(v is None for v in values):
        print(f"[Pending] {name}")
        continue

    results[name] = values

print()
print(f"{'Metric':<14}", end="")

for name in results:
    print(f"{name:>12}", end="")

print()
print("-" * (14 + 12 * len(results)))

for metric in [
    "Retention",
    *[m[0] for m in metrics],
]:
    print(f"{metric:<14}", end="")

    for runs in results.values():
        value = mean(r[metric] for r in runs)
        print(f"{value:>12.4f}", end="")

    print()

print("\n=== Random Seed Variance ===")

for name, runs in results.items():
    if len(runs) < 2:
        continue

    print(f"\n{name}")

    for metric in ["Group6", "Fine", "Part", "Visibility", "Mean IoU"]:
        values = [r[metric] for r in runs]

        print(
            f"{metric:<14} "
            f"{mean(values):.4f} ± {stdev(values):.4f}"
        )
