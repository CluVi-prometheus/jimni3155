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

cfg = load_config("configs/qlora_v11.yaml")

dataset = selected_rows(
    load_data(cfg),
    "validation",
    cfg,
)

gold = {str(r["row_id"]): r for r in dataset}

path = repo_path("outputs/preds/candidate_validation.jsonl")

rows = [
    json.loads(line)
    for line in path.read_text().splitlines()
]

assert len(rows) == len(gold)
assert {str(r["row_id"]) for r in rows} == gold.keys()
assert all(len(r["candidate_scores"]) == 27 for r in rows)

methods = {
    "Greedy": "baseline_prediction",
    "SumLogProb": "candidate_sum",
    "MeanLogProb": "candidate_mean",
}

report = {}

for field in ("group6", "defect"):
    print(f"\n===== {field} =====")
    print(
        f"{'Method':<16}{'Accuracy':>12}"
        f"{'Macro-F1':>12}{'W->C':>8}{'C->W':>8}"
    )

    y = [
        gold[str(r["row_id"])][field]
        for r in rows
    ]

    baseline = [
        r["baseline_prediction"][field]
        for r in rows
    ]

    report[field] = {}

    for name, key in methods.items():
        p = [r[key][field] for r in rows]

        improved = sum(
            b != t and a == t
            for t, b, a in zip(y, baseline, p)
        )

        degraded = sum(
            b == t and a != t
            for t, b, a in zip(y, baseline, p)
        )

        acc = accuracy_score(y, p)

        f1 = f1_score(
            y,
            p,
            average="macro",
            zero_division=0,
        )

        report[field][name] = {
            "accuracy": acc,
            "macro_f1": f1,
            "improved": improved,
            "degraded": degraded,
        }

        print(
            f"{name:<16}{acc:>12.4f}"
            f"{f1:>12.4f}{improved:>8}{degraded:>8}"
        )

output = repo_path("outputs/analysis/candidate.json")
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(report, indent=2))

print("\nSaved:", output)
