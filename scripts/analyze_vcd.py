# Resolve project resources independently of the caller's working directory.
import sys as _sys
from pathlib import Path as _BootstrapPath
_sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[1] / "src"))
from cluvi.core.paths import repo_path, cache_root, resource

import json
from pathlib import Path
from statistics import mean

from cluvi.core.common import load_config
from cluvi.data.dataset import load_data, selected_rows

cfg = load_config("configs/qlora_v11.yaml")
dataset = selected_rows(load_data(cfg), "validation", cfg)

gold = {str(r["row_id"]): r for r in dataset}

pred_root = repo_path("outputs/preds")
eval_root = repo_path("outputs/eval")

fields = [
    "part_scope",
    "part",
    "group6",
    "defect",
    "visibility",
]

names = {
    "Original": "qlora_original",
    "Control": "qlora_vcd_control",
    "Blur025": "qlora_vcd_blur025",
    "Blur100": "qlora_vcd_blur100",
    "Noise025": "qlora_vcd_noise025",
    "Noise100": "qlora_vcd_noise100",
}


def read(name):
    path = pred_root / f"{name}_validation.jsonl"

    rows = [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]

    result = {str(r["row_id"]): r for r in rows}

    assert len(rows) == len(result) == len(gold)
    assert result.keys() == gold.keys()

    return result


runs = {
    name: read(stem)
    for name, stem in names.items()
}

original = runs["Original"]
control = runs["Control"]

print("\n===== Alpha=0 Consistency =====")

for field in fields:
    changed = sum(
        original[i]["prediction"][field]
        != control[i]["prediction"][field]
        for i in gold
    )

    print(f"{field:<16} changed={changed}")

raw_changed = sum(
    original[i]["raw"] != control[i]["raw"]
    for i in gold
)

print("Raw output changed:", raw_changed)

print("\n===== Experiment Integrity =====")

for name, rows in runs.items():
    valid = sum(r["json_valid"] for r in rows.values())

    assert all(
        rows[i]["visual_tokens_input"]
        == original[i]["visual_tokens_input"]
        for i in gold
    )

    print(f"\n{name}: JSON={valid}/100")

    if name == "Original":
        continue

    stats = [r["vcd"] for r in rows.values()]

    assert all(s["first_logit_delta"] > 0 for s in stats)
    assert all(
        r["vcd"]["steps"] == r["output_tokens"]
        for r in rows.values()
    )

    changed_samples = sum(
        s["changed_tokens"] > 0 for s in stats
    )

    print("Changed samples:", changed_samples)
    print(
        "Mean changed tokens:",
        round(mean(s["changed_tokens"] for s in stats), 4),
    )
    print(
        "Mean first logit delta:",
        round(mean(s["first_logit_delta"] for s in stats), 4),
    )

    if name == "Control":
        assert changed_samples == 0


metrics = [
    ("Scope F1", "part_scope", "macro_f1"),
    ("Part F1", "part", "macro_f1"),
    ("Group6 F1", "group6", "macro_f1"),
    ("Group5 F1", "group5", "macro_f1"),
    ("Fine F1", "defect", "macro_f1"),
    ("Visibility F1", "visibility", "macro_f1"),
    ("Mean IoU", "grounding", "mean_iou"),
    ("IoU@0.5", "grounding", "iou_at_0_5"),
    ("Pointing", "grounding", "pointing_accuracy"),
    ("Retention", "efficiency", "retention_ratio_pct"),
    ("Prefill", "efficiency", "prefill_ms"),
    ("E2E", "efficiency", "e2e_ms"),
    ("VRAM", "efficiency", "peak_vram_gb"),
]

results = {}

for name, stem in names.items():
    path = eval_root / f"{stem}_validation.json"

    results[name] = json.loads(
        path.read_text()
    )["overall"]

print("\n===== Official Metrics =====")

print(f"{'Metric':<18}", end="")
for name in results:
    print(f"{name:>12}", end="")
print()

for label, section, key in metrics:
    print(f"{label:<18}", end="")

    for result in results.values():
        print(f"{result[section][key]:>12.4f}", end="")

    print()


groups = {
    "all": list(gold),
}

for visibility in ("localized", "diffuse", "not_visible"):
    groups[visibility] = [
        i for i in gold
        if gold[i]["visibility"] == visibility
    ]

report = {}

for name, rows in runs.items():
    if name in ("Original", "Control"):
        continue

    print(f"\n===== {name} =====")
    report[name] = {}

    for group, ids in groups.items():
        print(f"\n--- {group}: n={len(ids)} ---")

        print(
            f"{'Field':<14}{'Base':>10}{'VCD':>10}"
            f"{'Gain(pp)':>10}{'W->C':>7}{'C->W':>7}"
        )

        report[name][group] = {}

        for field in fields:
            targets = [
                i for i in ids
                if gold[i].get(field) is not None
            ]

            if not targets:
                continue

            before = [
                control[i]["prediction"][field] == gold[i][field]
                for i in targets
            ]

            after = [
                rows[i]["prediction"][field] == gold[i][field]
                for i in targets
            ]

            improved = sum(
                not b and a
                for b, a in zip(before, after)
            )

            degraded = sum(
                b and not a
                for b, a in zip(before, after)
            )

            base_acc = mean(before)
            new_acc = mean(after)
            gain = 100 * (new_acc - base_acc)

            report[name][group][field] = {
                "n": len(targets),
                "base_accuracy": base_acc,
                "accuracy": new_acc,
                "gain_pp": gain,
                "improved": improved,
                "degraded": degraded,
            }

            print(
                f"{field:<14}"
                f"{base_acc:>10.2%}"
                f"{new_acc:>10.2%}"
                f"{gain:>+10.2f}"
                f"{improved:>7}"
                f"{degraded:>7}"
            )


print("\n===== VCD Oracle =====")

methods = [
    "Control",
    "Blur025",
    "Blur100",
    "Noise025",
    "Noise100",
]

oracle_report = {}

for field in fields:
    ids = [
        i for i in gold
        if gold[i].get(field) is not None
    ]

    base_correct = sum(
        control[i]["prediction"][field] == gold[i][field]
        for i in ids
    )

    oracle_correct = sum(
        any(
            runs[m][i]["prediction"][field] == gold[i][field]
            for m in methods
        )
        for i in ids
    )

    n = len(ids)
    gain = 100 * (oracle_correct - base_correct) / n

    oracle_report[field] = {
        "baseline_accuracy": base_correct / n,
        "oracle_accuracy": oracle_correct / n,
        "gain_pp": gain,
        "recovered": oracle_correct - base_correct,
    }

    print(
        f"{field:<16}"
        f"{base_correct/n:>8.2%} -> "
        f"{oracle_correct/n:>8.2%} | "
        f"{gain:+.2f}pp"
    )

output = repo_path("outputs/analysis/vcd.json")

output.write_text(json.dumps({
    "official_metrics": results,
    "subgroup_analysis": report,
    "oracle": oracle_report,
}, indent=2))

print("\nSaved:", output)
