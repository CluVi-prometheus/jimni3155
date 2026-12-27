from ..core.paths import repo_path, resource, cache_root
import os
import argparse
import json
import math
from statistics import mean, median

from sklearn.metrics import accuracy_score, f1_score

from ..core.common import load_config, dump_json
from ..data.dataset import load_split

FIELDS = ("part_scope", "part", "group6", "group5", "defect", "visibility")


def group5(group):
    return "physical_defect" if group in ("damage", "manufacturing") else group


def gold(row, field, split):
    if split == "validation" or row["defect_split"] == "test":
        return row.get(field)
    if row["defect_split"] == "test_blind" and not row.get("human_check_excluded"):
        if field in ("group6", "group5", "visibility"):
            return row.get("human_check_" + field)
    return None


def valid_box(box):
    if not isinstance(box, dict):
        return False
    b = box.get("bbox")
    idx = box.get("image_index")
    return (type(idx) is int and idx >= 0 and isinstance(b, (list, tuple)) and len(b) == 4
            and all(type(x) in (int, float) and math.isfinite(x) for x in b)
            and 0 <= b[0] < b[2] <= 1 and 0 <= b[1] < b[3] <= 1)


def iou(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
    return intersection / union


def grounding(row, pred, image_count=None):
    if row.get("visibility") != "localized":
        return None
    gt = [b for b in (row.get("boxes") or []) if valid_box(b)]
    if not gt:
        return None
    boxes = pred.get("boxes") or []
    if pred.get("visibility") != "localized" or not isinstance(boxes, list) or not boxes or not valid_box(boxes[0]):
        return 0.0, False
    box = boxes[0]
    if image_count is not None and box["image_index"] >= image_count:
        return 0.0, False
    matches = [b["bbox"] for b in gt if b["image_index"] == box["image_index"]]
    if not matches:
        return 0.0, False
    a = box["bbox"]
    x, y = (a[0]+a[2])/2, (a[1]+a[3])/2
    return max(iou(a,b) for b in matches), any(b[0]<=x<=b[2] and b[1]<=y<=b[3] for b in matches)


def score(predictions, dataset, split, *, report_sure=False):
    by_id = {str(p["row_id"]): p for p in predictions}
    if len(by_id) != len(predictions) or set(by_id) != {str(i) for i in dataset["row_id"]}:
        raise ValueError("Prediction IDs must exactly match the selected split, with no duplicates")
    def classification(rows, fields):
        report = {}
        for field in fields:
            y, p = [], []
            for row in rows:
                g = gold(row, field, split)
                if g is None or g == "":
                    continue
                pred = by_id[str(row["row_id"])].get("prediction") or {}
                value = group5(pred.get("group6")) if field == "group5" else pred.get(field)
                y.append(g)
                p.append(value if isinstance(value, str) and value else "__INVALID__")
            coverage = sum(v != "__INVALID__" for v in p)
            report[field] = {"n": len(y), "prediction_coverage": coverage/len(y) if y else None,
                             "accuracy": float(accuracy_score(y,p)) if y and coverage else None,
                             "macro_f1": float(f1_score(y,p,labels=sorted(set(y)),average="macro",zero_division=0)) if y and coverage else None}
        return report

    def subset(rows):
        report = classification(rows, FIELDS)
        points = []
        for row in rows:
            if split == "test" and row["defect_split"] != "test":
                continue
            rec = by_id[str(row["row_id"])]
            g = grounding(row, rec.get("prediction") or {}, rec.get("image_count"))
            if g is not None:
                points.append(g)
        report["grounding"] = {"n": len(points), "mean_iou": mean(x[0] for x in points) if points else None,
                               "iou_at_0_5": mean(x[0]>=.5 for x in points) if points else None,
                               "pointing_accuracy": mean(x[1] for x in points) if points else None}
        records = [by_id[str(r["row_id"])] for r in rows]
        def numbers(key):
            values = [r.get(key) for r in records]
            return values if values and all(type(v) in (int,float) and math.isfinite(v) for v in values) else []
        original, kept = numbers("visual_tokens_input"), numbers("visual_tokens_kept")
        report["efficiency"] = {"n": len(records), "retention_ratio_pct": 100*sum(kept)/sum(original) if original and kept and sum(original)>0 else None}
        for key in ("prefill_ms", "e2e_ms", "peak_vram_gb"):
            values = numbers(key)
            report["efficiency"][key] = (max(values) if key == "peak_vram_gb" else median(values)) if values else None
        return report
    rows = list(dataset)
    result = {"split": split, "overall": subset(rows)}
    if report_sure:
        sure = [r for r in rows if r["claude_unsure"] is False]
        result["claude_sure"] = classification(sure, ("group6", "group5", "defect"))
    if split == "test":
        for name in ("test", "test_blind"):
            result[name] = subset([r for r in rows if r["defect_split"] == name])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--split", choices=["validation", "test"], required=True)
    parser.add_argument("--out")
    args = parser.parse_args()
    cfg = load_config(args.config)
    ds = load_split(cfg, args.split, text_only=True)
    with open(repo_path(args.predictions), encoding="utf-8") as f:
        preds = [json.loads(line) for line in f if line.strip()]
    explicit = cfg["data"].get("explicit_splits", False)
    report = score(preds, ds, args.split, report_sure=explicit)
    if explicit:
        report["dataset_revision"] = cfg["data"]["revision"]
        report["model_revision"] = cfg["model"]["revision"]
    if args.out:
        dump_json(args.out, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
