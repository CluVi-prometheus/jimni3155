"""Measure a stratified CPU candidate pool and summarize actual training attempts."""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cluvi.core.common import dump_json, load_config


def choose(profiles):
    selected = {}
    def take(name, rows, count):
        for row in rows:
            rid = row["row_id"]
            if rid not in selected:
                selected[rid] = dict(row, category=name)
                count -= 1
                if not count:
                    return
        raise ValueError(f"Not enough {name} stress candidates")

    def ranked(key):
        return sorted(profiles, key=lambda row: row[key], reverse=True)

    take("long_sequence", ranked("sequence_length"), 6)
    take("high_visual", ranked("visual_tokens"), 6)
    take("long_review", ranked("review_tokens"), 5)
    take("four_images", (p for p in profiles if p["image_count"] == 4), 5)
    take("grounding", (p for p in profiles if p["grounding"]), 5)
    ordered = ranked("sequence_length")
    median = ordered[len(ordered) // 2]["sequence_length"]
    take("ordinary", sorted(profiles, key=lambda r: abs(r["sequence_length"] - median)), 5)
    return list(selected.values())


def prepare(cfg, work):
    import torch
    from cluvi.data.dataset import load_split
    from cluvi.models.qwen25_vl import build_processor
    from cluvi.training.memory import describe
    from cluvi.training.train import ComplaintDataset, VisionCollator

    torch.set_num_threads(2)
    processor = build_processor(cfg)
    rows = load_split(cfg, "train")
    data = ComplaintDataset(rows, cfg["model"]["max_images"])
    collate = VisionCollator(processor, cfg["training"]["max_length"])
    # The unchanged prompt builder uses the first 2,000 review characters.
    lengths = [len(ids) for ids in processor.tokenizer(
        [str(s or "")[:2000] for s in rows["review"]], add_special_tokens=False,
        truncation=False)["input_ids"]]
    rng = random.Random(cfg["data"]["seed"])
    indices = list(range(len(rows)))
    rng.shuffle(indices)
    four = [i for i, files in enumerate(rows["image_files"]) if len(files) == 4]
    grounded = [i for i, boxes in enumerate(rows["boxes"]) if boxes]
    pool = (indices[:40] + rng.sample(four, 48) + rng.sample(grounded, 24)
            + sorted(indices, key=lengths.__getitem__, reverse=True)[:24])
    profiles = []
    for i in dict.fromkeys(pool):
        item = data[i]
        row = item[0]
        batch = collate([item])
        profiles.append(dict(row_id=row["row_id"], review_tokens=lengths[i],
                             grounding=bool(row["boxes"] and row["visibility"] == "localized"),
                             **describe(batch, processor)))
        del batch
    chosen = choose(profiles)
    dump_json(work / "stress_selection.json", dict(config=cfg, candidates=len(profiles),
                                                  max_review_tokens=max(lengths), selected=chosen))
    dump_json(work / "stress_ids.json", [p["row_id"] for p in chosen])
    print("Measured", len(profiles), "selected", len(chosen))


def summarize(work):
    directory = work / "stress"
    selected = json.loads((work / "stress_selection.json").read_text())["selected"]
    rows = {p["row_id"]: dict(category=p["category"], attempts=0, retries=0, ooms=0,
                              completed=False, peak_allocated=0, peak_reserved=0) for p in selected}
    with (directory / "attempts.jsonl").open() as f:
        for line in f:
            event = json.loads(line)
            row = rows[event["row_id"]]
            row["attempts"] += 1
            row["retries"] += int(event["stage"] == "retry")
            row["ooms"] += int(event["outcome"] == "oom")
            row["completed"] = event["outcome"] == "success"
            row["final_wh"] = event["processed_wh"]
            row["final_visual_tokens"] = event["visual_tokens"]
            for key in ("peak_allocated", "peak_reserved"):
                row[key] = max(row[key], event[key])
    report = dict(rows=rows, peak_allocated_bytes=max(r["peak_allocated"] for r in rows.values()),
                  peak_reserved_bytes=max(r["peak_reserved"] for r in rows.values()),
                  oom_attempts=sum(r["ooms"] for r in rows.values()),
                  retry_attempts=sum(r["retries"] for r in rows.values()),
                  recovered=sum(bool(r["ooms"]) and r["completed"] for r in rows.values()),
                  completed=sum(r["completed"] for r in rows.values()))
    dump_json(directory / "stress_report.json", report)
    print({k: v for k, v in report.items() if k != "rows"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("--config", default="configs/amazon_v2_continued.yaml")
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    if args.validate:
        selection = json.loads((args.work / "stress_selection.json").read_text())
        ids = json.loads((args.work / "stress_ids.json").read_text())
        if (selection["config"] != load_config(args.config) or len(set(ids)) != 32
                or ids != [p["row_id"] for p in selection["selected"]]):
            raise ValueError("Stress config or selected IDs differ")
        if (args.work / "stress").exists():
            run = json.loads((args.work / "stress/run_config.json").read_text())
            report = json.loads((args.work / "stress/stress_report.json").read_text())
            run["config"]["training"]["output_dir"] = selection["config"]["training"]["output_dir"]
            if run["config"] != selection["config"] or run["row_ids"] != ids or report["completed"] != 32:
                raise ValueError("Stress run is incomplete or mismatched")
    elif args.summary:
        summarize(args.work)
    else:
        if (args.work / "stress_ids.json").exists():
            raise FileExistsError("Use a fresh directory for stress selection")
        prepare(load_config(args.config), args.work)
