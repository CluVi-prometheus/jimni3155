"""Compare historical train IDs and new per-attempt measurements on CPU."""
import argparse
import json
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def records(path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def historical_rows(rows, ids):
    """Restore the recorded training subset in run_config order."""
    index = {rid: i for i, rid in enumerate(rows["row_id"])}
    missing = [rid for rid in ids if rid not in index]
    if missing:
        raise ValueError(f"Historical row_ids missing from training split: {missing}")
    return rows.select([index[rid] for rid in ids])


def summarize(rows):
    result = {"n": len(rows)}
    if rows:
        for key in ("image_count", "visual_tokens", "text_tokens", "sequence_length",
                    "supervised_tokens", "peak_allocated", "peak_reserved", "inactive_split"):
            if key in rows[0]:
                result[key] = round(statistics.mean(r[key] for r in rows), 2)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("history", type=Path)
    parser.add_argument("--smoke-ids", type=Path)
    parser.add_argument("--per-group", type=int, default=6)
    parser.add_argument("--profile", type=Path, help="Reprocess historical training inputs on CPU")
    parser.add_argument("--runs", type=Path, nargs="+", default=[])
    args = parser.parse_args()
    run = json.loads((args.history / "run_config.json").read_text())
    ids = run["row_ids"]
    ooms = records(args.history / "oom_skipped.jsonl")
    failed = Counter(r["row_id"] for r in ooms if r["stage"] == "main")
    groups = {"normal": [i for i in ids if i not in failed],
              "persistent": [i for i in ids if failed[i] == run["config"]["training"]["epochs"]],
              "intermittent": [i for i in ids if 0 < failed[i] < run["config"]["training"]["epochs"]]}
    print("Historical main OOM counts", dict(Counter(failed.values())), "normal", len(groups["normal"]))
    if args.smoke_ids:
        rng = random.Random(42)
        selected = [i for g in ("normal", "persistent") for i in rng.sample(groups[g], args.per_group)]
        with args.smoke_ids.open("x") as f:
            json.dump(selected, f)
    if args.profile:
        from cluvi.training.train import VisionCollator, ComplaintDataset
        from cluvi.training.memory import describe
        from cluvi.data.dataset import load_data, selected_rows
        from cluvi.models.qwen25_vl import build_processor
        cfg = run["config"]
        processor = build_processor(cfg)
        collator = VisionCollator(processor, cfg["training"]["max_length"])
        rows = historical_rows(selected_rows(load_data(cfg), "train", cfg), ids)
        data = ComplaintDataset(rows, cfg["model"]["max_images"])
        with args.profile.open("x") as f:
            for i, rid in enumerate(ids):
                f.write(json.dumps(dict(row_id=rid, **describe(collator([data[i]]), processor))) + "\n")
        profile = records(args.profile)
        for name, members in groups.items():
            print(name, summarize([r for r in profile if r["row_id"] in members]))
    paired = []
    for path in args.runs:
        attempts = records(path / "attempts.jsonl")
        main_rows = [r for r in attempts if r["stage"] == "main"]
        print(path, "OOM phases", dict(Counter(r["phase"] for r in attempts if r["outcome"] == "oom")))
        for name, members in groups.items():
            rows = [r for r in main_rows if r["row_id"] in members]
            print(name, "main OOM", sum(r["outcome"] == "oom" for r in rows), summarize(rows))
        paired.append({(r["epoch"], r["row_id"]): r for r in main_rows})
    if len(paired) == 2:
        a, b = paired
        if a.keys() != b.keys() or any(a[k]["original"] != b[k]["original"] for k in a):
            raise ValueError("Unmatched main attempts")
        changes = [(b[k]["peak_allocated"] - a[k]["peak_allocated"]) / 2**20
                   for k in a if a[k]["outcome"] == b[k]["outcome"] == "success"]
        print("Paired successful attempts", len(changes), "mean delta MiB",
              round(statistics.mean(changes), 2) if changes else None,
              "OOM to success", sum(a[k]["outcome"] == "oom" and b[k]["outcome"] == "success" for k in a))


if __name__ == "__main__":
    main()
