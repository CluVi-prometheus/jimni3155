# Resolve project resources independently of the caller's working directory.
import sys as _sys
from pathlib import Path as _BootstrapPath
_sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[1] / "src"))
from cluvi.core.paths import repo_path, cache_root, resource

import json
from collections import defaultdict
from pathlib import Path

from cluvi.core.common import load_config
from cluvi.data.dataset import load_data, selected_rows


def load_predictions(ratio):
    path = repo_path(f"outputs/preds/qlora_hawk{ratio}_validation.jsonl")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return {str(r["row_id"]): r for r in rows}


cfg = load_config("configs/qlora_v11.yaml")
dataset = selected_rows(load_data(cfg), "validation", cfg)

gold = {str(row["row_id"]): row for row in dataset}
full = load_predictions(100)

fields = ["part_scope", "part", "group6", "defect", "visibility"]

output = repo_path("outputs/analysis")
output.mkdir(parents=True, exist_ok=True)

for ratio in (75, 50, 25):
    pruned = load_predictions(ratio)

    assert gold.keys() == full.keys() == pruned.keys()

    transitions = defaultdict(lambda: defaultdict(int))
    by_defect = defaultdict(lambda: defaultdict(int))
    changes = []

    for row_id, row in gold.items():
        before = full[row_id]["prediction"]
        after = pruned[row_id]["prediction"]

        for field in fields:
            target = row.get(field)

            if target is None:
                continue

            old_correct = before.get(field) == target
            new_correct = after.get(field) == target

            status = {
                (True, True): "CC",
                (False, True): "WC",
                (True, False): "CW",
                (False, False): "WW",
            }[(old_correct, new_correct)]

            transitions[field][status] += 1

            if field == "defect":
                by_defect[str(target)][status] += 1

            if status in ("WC", "CW"):
                changes.append({
                    "row_id": row_id,
                    "field": field,
                    "transition": status,
                    "domain": row.get("domain"),
                    "gold_defect": row.get("defect"),
                    "gold_visibility": row.get("visibility"),
                    "gold": target,
                    "full": before.get(field),
                    "pruned": after.get(field),
                    "review": row.get("review"),
                    "visual_tokens": full[row_id]["visual_tokens_input"],
                })

    print(f"\n===== HAWK {ratio}% =====")
    print(f"{'Field':<16}{'C->C':>7}{'W->C':>7}{'C->W':>7}{'W->W':>7}{'Net':>7}")

    for field in fields:
        c = transitions[field]
        net = c["WC"] - c["CW"]

        print(
            f"{field:<16}{c['CC']:>7}{c['WC']:>7}"
            f"{c['CW']:>7}{c['WW']:>7}{net:>+7}"
        )

    print("\n--- Fine defect breakdown ---")
    print(f"{'Defect':<24}{'N':>5}{'W->C':>7}{'C->W':>7}{'Net':>7}")

    for defect, c in sorted(by_defect.items()):
        n = sum(c.values())
        net = c["WC"] - c["CW"]

        print(
            f"{defect:<24}{n:>5}{c['WC']:>7}"
            f"{c['CW']:>7}{net:>+7}"
        )

    path = output / f"hawk{ratio}_changes.jsonl"

    with path.open("w") as f:
        for change in changes:
            f.write(json.dumps(change, ensure_ascii=False) + "\n")

    print("Saved:", path)
