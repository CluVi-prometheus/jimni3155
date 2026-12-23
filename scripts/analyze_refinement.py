# Resolve project resources independently of the caller's working directory.
import sys as _sys
from pathlib import Path as _BootstrapPath
_sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[1] / "src"))
from cluvi.core.paths import repo_path, cache_root, resource

import json
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score

from cluvi.core.common import load_config
from cluvi.data.dataset import load_data, selected_rows

root = repo_path("outputs/preds")

cfg = load_config("configs/qlora_v11.yaml")
dataset = selected_rows(load_data(cfg), "validation", cfg)
gold = {str(r["row_id"]): r for r in dataset}

fields = [
    "part_scope",
    "part",
    "group6",
    "defect",
    "visibility",
]

names = {
    "Full": "qlora_hawk100",
    "HAWK75": "qlora_hawk75",
    "HAWK50": "qlora_hawk50",
    "HAWK25": "qlora_hawk25",
    "Res75": "qlora_resolution75",
    "Res50": "qlora_resolution50",
    "Res25": "qlora_resolution25",
    "High150": "qlora_highres150",
    "High200": "qlora_highres200",
    "ResVote3": "resolution_vote3",
    "ResVote4": "resolution_vote4",
    "HAWKVote3": "hawk_vote3",
    "CombinedVote5": "combined_vote5",
}

predictions = {}

for name, stem in names.items():
    path = root / f"{stem}_validation.jsonl"

    if not path.exists():
        print("[Missing]", name)
        continue

    rows = [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]

    pred = {
        str(r["row_id"]): r["prediction"]
        for r in rows
    }

    assert len(rows) == len(gold)
    assert pred.keys() == gold.keys()

    predictions[name] = pred

sets = {
    "Original Oracle": [
        "Full", "HAWK75", "HAWK50", "HAWK25",
        "Res75", "Res50", "Res25",
    ],
    "HighRes Oracle": [
        "Full", "High150", "High200",
    ],
    "Extended Oracle": [
        "Full", "HAWK75", "HAWK50", "HAWK25",
        "Res75", "Res50", "Res25",
        "High150", "High200",
    ],
}

for name, methods in sets.items():
    print(f"\n===== {name} =====")
    print(f"{'Field':<16}{'Full':>8}{'Oracle':>8}{'Gain':>9}")

    for field in fields:
        ids = [
            i for i in gold
            if gold[i].get(field) is not None
        ]

        base = sum(
            predictions["Full"][i].get(field) == gold[i][field]
            for i in ids
        )

        oracle = sum(
            any(
                predictions[m][i].get(field) == gold[i][field]
                for m in methods
            )
            for i in ids
        )

        n = len(ids)

        print(
            f"{field:<16}{base/n:>8.3f}{oracle/n:>8.3f}"
            f"{100*(oracle-base)/n:>+8.1f}p"
        )

print("\n===== Quality Comparison: Macro-F1 =====")
print(f"{'Method':<18}", end="")

for field in fields:
    print(f"{field:>14}", end="")
print()

report = {}

for name, pred in predictions.items():
    print(f"{name:<18}", end="")
    report[name] = {}

    for field in fields:
        ids = [
            i for i in gold
            if gold[i].get(field) is not None
        ]

        y = [str(gold[i][field]) for i in ids]
        p = [str(pred[i].get(field, "__invalid__")) for i in ids]

        f1 = f1_score(y, p, average="macro", zero_division=0)
        acc = accuracy_score(y, p)

        report[name][field] = {
            "macro_f1": f1,
            "accuracy": acc,
        }

        print(f"{f1:>14.4f}", end="")
    print()

print("\n===== High150 Error Transitions =====")

for field in fields:
    improved = []
    degraded = []

    for i, row in gold.items():
        target = row.get(field)

        if target is None:
            continue

        old = predictions["Full"][i].get(field) == target
        new = predictions["High150"][i].get(field) == target

        if not old and new:
            improved.append(i)
        elif old and not new:
            degraded.append(i)

    print(
        f"{field:<16} "
        f"improved={len(improved)} "
        f"degraded={len(degraded)}"
    )

output = repo_path("outputs/analysis/refinement.json")
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(report, indent=2))

print("\nSaved:", output)
