# Resolve project resources independently of the caller's working directory.
import sys as _sys
from pathlib import Path as _BootstrapPath
_sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[1] / "src"))
from cluvi.core.paths import repo_path, cache_root, resource

import json
from pathlib import Path
from statistics import mean

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)

from cluvi.core.common import load_config
from cluvi.data.dataset import load_data, selected_rows

cfg = load_config("configs/qlora_v11.yaml")
dataset = selected_rows(load_data(cfg), "validation", cfg)

gold = {str(r["row_id"]): r for r in dataset}

path = repo_path("outputs/preds/qlora_confidence_validation.jsonl")
rows = [json.loads(line) for line in path.read_text().splitlines()]

assert len(rows) == 100
assert {str(r["row_id"]) for r in rows} == gold.keys()

fields = [
    "part_scope",
    "part",
    "group6",
    "defect",
    "visibility",
]

signals = {
    "LogProb": ("mean_logprob", -1),
    "MinProb": ("min_prob", -1),
    "Entropy": ("mean_entropy", 1),
    "Margin": ("mean_margin", -1),
}

report = {}

for field in fields:
    records = []

    for row in rows:
        target = gold[str(row["row_id"])].get(field)
        confidence = (row.get("confidence") or {}).get(field)

        if target is None or confidence is None:
            continue

        pred = row["prediction"].get(field)

        if confidence["value"] != pred:
            continue

        records.append({
            "error": int(pred != target),
            **confidence,
        })

    labels = [r["error"] for r in records]
    correct = [r for r in records if not r["error"]]
    wrong = [r for r in records if r["error"]]

    print(f"\n===== {field} =====")
    print(
        f"Coverage={len(records)}/100 | "
        f"Correct={len(correct)} | Wrong={len(wrong)}"
    )

    if not correct or not wrong:
        print("Insufficient class variation")
        continue

    report[field] = {}

    print(
        f"{'Signal':<12}{'AUROC':>9}{'AUPRC':>9}"
        f"{'Correct':>12}{'Wrong':>12}"
    )

    for name, (key, direction) in signals.items():
        values = [direction * r[key] for r in records]

        auc = roc_auc_score(labels, values)
        ap = average_precision_score(labels, values)

        c_mean = mean(r[key] for r in correct)
        w_mean = mean(r[key] for r in wrong)

        report[field][name] = {
            "auroc": auc,
            "auprc": ap,
            "error_rate": mean(labels),
            "correct_mean": c_mean,
            "wrong_mean": w_mean,
        }

        print(
            f"{name:<12}{auc:>9.4f}{ap:>9.4f}"
            f"{c_mean:>12.4f}{w_mean:>12.4f}"
        )

output = repo_path("outputs/analysis/confidence.json")
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(report, indent=2))

print("\nSaved:", output)
