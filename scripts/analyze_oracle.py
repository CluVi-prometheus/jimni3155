# Resolve project resources independently of the caller's working directory.
import sys as _sys
from pathlib import Path as _BootstrapPath
_sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[1] / "src"))
from cluvi.core.paths import repo_path, cache_root, resource

import json
from pathlib import Path

from cluvi.core.common import load_config
from cluvi.data.dataset import load_data, selected_rows

ROOT = repo_path("outputs/preds")

cfg = load_config("configs/qlora_v11.yaml")
dataset = selected_rows(load_data(cfg), "validation", cfg)

gold = {str(row["row_id"]): row for row in dataset}

fields = [
    "part_scope",
    "part",
    "group6",
    "defect",
    "visibility",
]


def load_predictions(name):
    path = ROOT / f"{name}.jsonl"

    with path.open() as f:
        rows = [json.loads(line) for line in f if line.strip()]

    result = {
        str(row["row_id"]): row["prediction"]
        for row in rows
    }

    assert len(rows) == len(gold)
    assert result.keys() == gold.keys()

    return result


names = {
    "Full": "qlora_hawk100_validation",
    "HAWK75": "qlora_hawk75_validation",
    "HAWK50": "qlora_hawk50_validation",
    "HAWK25": "qlora_hawk25_validation",
    "Res75": "qlora_resolution75_validation",
    "Res50": "qlora_resolution50_validation",
    "Res25": "qlora_resolution25_validation",
}

predictions = {
    name: load_predictions(path)
    for name, path in names.items()
}

groups = {
    "HAWK Oracle": ["Full", "HAWK75", "HAWK50", "HAWK25"],
    "Resolution Oracle": ["Full", "Res75", "Res50", "Res25"],
    "Combined Oracle": list(predictions),
}

report = {}

for group, methods in groups.items():
    print(f"\n===== {group} =====")

    print(
        f"{'Field':<16}{'Full':>8}{'Oracle':>8}"
        f"{'Gain':>9}{'Recovered':>11}{'All Wrong':>11}"
    )

    result = {}

    for field in fields:
        n = 0
        full_correct = 0
        oracle_correct = 0
        recovered = 0

        for row_id, row in gold.items():
            target = row.get(field)

            if target is None:
                continue

            n += 1

            base_ok = (
                predictions["Full"][row_id].get(field) == target
            )

            any_ok = any(
                predictions[method][row_id].get(field) == target
                for method in methods
            )

            full_correct += base_ok
            oracle_correct += any_ok
            recovered += not base_ok and any_ok

        base_acc = full_correct / n
        oracle_acc = oracle_correct / n

        result[field] = {
            "n": n,
            "full_accuracy": base_acc,
            "oracle_accuracy": oracle_acc,
            "recovered": recovered,
            "all_wrong": n - oracle_correct,
        }

        print(
            f"{field:<16}{base_acc:>8.3f}{oracle_acc:>8.3f}"
            f"{(oracle_acc-base_acc)*100:>+8.1f}p"
            f"{recovered:>11}{n-oracle_correct:>11}"
        )

    report[group] = result

path = repo_path("outputs/analysis/oracle.json")
path.write_text(json.dumps(report, indent=2))
print("\nSaved:", path)
