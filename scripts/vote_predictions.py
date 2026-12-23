# Resolve project resources independently of the caller's working directory.
import sys as _sys
from pathlib import Path as _BootstrapPath
_sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[1] / "src"))
from cluvi.core.paths import repo_path, cache_root, resource

import json
from pathlib import Path
from collections import Counter

ROOT = repo_path("outputs/preds")

fields = [
    "part_scope",
    "part",
    "group6",
    "defect",
    "visibility",
]


def read(name):
    path = ROOT / f"{name}.jsonl"

    return {
        str(row["row_id"]): row
        for row in map(json.loads, path.read_text().splitlines())
    }


full = "qlora_hawk100_validation"

experiments = {
    "resolution_vote3": [
        full,
        "qlora_resolution50_validation",
        "qlora_resolution25_validation",
    ],
    "resolution_vote4": [
        full,
        "qlora_resolution75_validation",
        "qlora_resolution50_validation",
        "qlora_resolution25_validation",
    ],
    "hawk_vote3": [
        full,
        "qlora_hawk75_validation",
        "qlora_hawk50_validation",
    ],
    "combined_vote5": [
        full,
        "qlora_hawk75_validation",
        "qlora_hawk50_validation",
        "qlora_resolution75_validation",
        "qlora_resolution50_validation",
    ],
}

for name, methods in experiments.items():
    runs = [read(method) for method in methods]

    assert all(run.keys() == runs[0].keys() for run in runs)

    selected = Counter()
    path = ROOT / f"{name}_validation.jsonl"

    with path.open("w") as f:
        for row_id in runs[0]:
            candidates = [run[row_id] for run in runs]

            votes = {
                field: Counter(
                    candidate["prediction"].get(field)
                    for candidate in candidates
                )
                for field in fields
            }

            scores = [
                sum(
                    votes[field][candidate["prediction"].get(field)]
                    for field in fields
                )
                for candidate in candidates
            ]

            # Prefer Full when consensus scores are tied.
            index = max(range(len(scores)), key=lambda i: scores[i])

            result = dict(candidates[index])
            result["fusion_method"] = name
            result["selected_candidate"] = methods[index]
            result["consensus_score"] = scores[index]

            for key in (
                "prefill_ms",
                "e2e_ms",
                "peak_vram_gb",
                "visual_tokens_input",
                "visual_tokens_kept",
            ):
                result.pop(key, None)

            selected[methods[index]] += 1

            f.write(json.dumps(result, ensure_ascii=False) + "\n")

    print(f"\n===== {name} =====")
    print(dict(selected))
    print("Saved:", path)
