# Resolve project resources independently of the caller's working directory.
import sys as _sys
from pathlib import Path as _BootstrapPath
_sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[1] / "src"))
from cluvi.core.paths import repo_path, cache_root, resource

import json
from pathlib import Path

from cluvi.core.common import load_config
from cluvi.data.dataset import load_data, selected_rows

cfg = load_config("configs/qlora_v11.yaml")
dataset = selected_rows(load_data(cfg), "validation", cfg)
gold = {str(r["row_id"]): r for r in dataset}

path = repo_path("outputs/preds/qlora_confidence_validation.jsonl")
rows = [json.loads(line) for line in path.read_text().splitlines()]

signals = {
    "part_scope": ("mean_entropy", 1),
    "part": ("mean_entropy", 1),
    "group6": ("min_prob", -1),
    "defect": ("mean_margin", -1),
    "visibility": ("min_prob", -1),
}

report = {}

for field, (key, direction) in signals.items():
    records = []

    for row in rows:
        target = gold[str(row["row_id"])].get(field)
        confidence = (row.get("confidence") or {}).get(field)
        pred = row["prediction"].get(field)

        if target is None or confidence is None:
            continue

        if confidence["value"] != pred:
            continue

        records.append({
            "row_id": row["row_id"],
            "risk": direction * confidence[key],
            "error": int(pred != target),
        })

    records.sort(key=lambda r: r["risk"])

    n = len(records)
    total_errors = sum(r["error"] for r in records)

    print(f"\n===== {field} =====")
    print(f"Signal: {key}")
    print(f"Total errors: {total_errors}/{n}")

    print(
        f"{'Coverage':>10}{'Accuracy':>12}"
        f"{'Errors caught':>16}{'Error Recall':>15}"
        f"{'Review Prec.':>15}"
    )

    results = []

    for coverage in (1.0, 0.95, 0.90, 0.80, 0.70, 0.60, 0.50):
        k = max(1, int(n * coverage))

        accepted = records[:k]
        rejected = records[k:]

        accepted_errors = sum(r["error"] for r in accepted)
        caught = sum(r["error"] for r in rejected)

        accuracy = 1 - accepted_errors / k
        recall = caught / total_errors if total_errors else 0
        precision = caught / len(rejected) if rejected else None

        results.append({
            "coverage": k / n,
            "accuracy": accuracy,
            "errors_caught": caught,
            "error_recall": recall,
            "review_precision": precision,
        })

        precision_text = (
            f"{precision:.2%}" if precision is not None else "-"
        )

        print(
            f"{k/n:>10.0%}{accuracy:>12.2%}"
            f"{caught:>7}/{total_errors:<8}"
            f"{recall:>15.2%}{precision_text:>15}"
        )

    risks = []
    accumulated_errors = 0

    for i, row in enumerate(records, start=1):
        accumulated_errors += row["error"]
        risks.append(accumulated_errors / i)

    aurc = sum(risks) / n

    report[field] = {
        "signal": key,
        "aurc": aurc,
        "results": results,
    }

    print(f"AURC: {aurc:.6f}")

output = repo_path("outputs/analysis/risk_coverage.json")
output.write_text(json.dumps(report, indent=2))

print("\nSaved:", output)
