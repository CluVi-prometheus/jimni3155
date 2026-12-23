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
root = repo_path("outputs/preds")

conditions = [
    "original",
    "blur_light",
    "blur_heavy",
    "noise_light",
    "noise_heavy",
]

fields = [
    "part_scope",
    "part",
    "group6",
    "defect",
    "visibility",
]


def read(condition):
    path = root / f"qlora_{condition}_validation.jsonl"

    rows = [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]

    result = {str(r["row_id"]): r for r in rows}

    assert len(rows) == len(result) == len(gold)
    assert result.keys() == gold.keys()

    return result


runs = {name: read(name) for name in conditions}
original = runs["original"]

reference = {
    str(r["row_id"]): r
    for r in map(
        json.loads,
        (root / "qlora_confidence_validation.jsonl")
        .read_text().splitlines(),
    )
}

assert reference.keys() == original.keys()

changed = sum(
    original[i]["prediction"] != reference[i]["prediction"]
    for i in gold
)

print("Original vs previous baseline changed:", changed)

groups = {
    "all": list(gold),
    "localized": [
        i for i in gold
        if gold[i]["visibility"] == "localized"
    ],
    "diffuse": [
        i for i in gold
        if gold[i]["visibility"] == "diffuse"
    ],
    "not_visible": [
        i for i in gold
        if gold[i]["visibility"] == "not_visible"
    ],
}

report = {}

for condition, rows in runs.items():
    assert all(
        rows[i]["visual_tokens_input"]
        == original[i]["visual_tokens_input"]
        for i in gold
    )

    print(f"\n===== {condition} =====")
    report[condition] = {}

    for group, ids in groups.items():
        print(f"\n--- {group}: n={len(ids)} ---")

        if not ids:
            continue

        print(
            f"{'Field':<14}{'Base Acc':>10}{'New Acc':>10}"
            f"{'Change':>10}{'W->C':>7}{'C->W':>7}"
            f"{'Delta H':>12}"
        )

        report[condition][group] = {}

        for field in fields:
            targets = [i for i in ids if gold[i].get(field) is not None]

            if not targets:
                continue

            before_correct = []
            after_correct = []
            prediction_changes = []
            entropy_deltas = []

            for i in targets:
                target = gold[i][field]

                before = original[i]["prediction"].get(field)
                after = rows[i]["prediction"].get(field)

                before_correct.append(before == target)
                after_correct.append(after == target)
                prediction_changes.append(before != after)

                c0 = (original[i].get("confidence") or {}).get(field)
                c1 = (rows[i].get("confidence") or {}).get(field)

                if c0 and c1:
                    entropy_deltas.append(
                        c1["mean_entropy"]
                        - c0["mean_entropy"]
                    )

            base_acc = mean(before_correct)
            new_acc = mean(after_correct)
            change_rate = mean(prediction_changes)

            improved = sum(
                not b and a
                for b, a in zip(before_correct, after_correct)
            )

            degraded = sum(
                b and not a
                for b, a in zip(before_correct, after_correct)
            )

            delta_h = (
                mean(entropy_deltas)
                if entropy_deltas else None
            )

            report[condition][group][field] = {
                "n": len(targets),
                "base_accuracy": base_acc,
                "accuracy": new_acc,
                "prediction_change_rate": change_rate,
                "improved": improved,
                "degraded": degraded,
                "entropy_delta": delta_h,
            }

            delta_text = (
                f"{delta_h:+.4f}"
                if delta_h is not None else "-"
            )

            print(
                f"{field:<14}"
                f"{base_acc:>10.2%}"
                f"{new_acc:>10.2%}"
                f"{change_rate:>10.2%}"
                f"{improved:>7}{degraded:>7}"
                f"{delta_text:>12}"
            )

path = repo_path("outputs/analysis/perturbation.json")
path.write_text(json.dumps(report, indent=2))

print("\nSaved:", path)
