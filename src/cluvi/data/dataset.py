from collections import Counter
import os
from ..core.paths import resource
from PIL import Image, ImageOps
from datasets import load_dataset


def load_data(config):
    d = config["data"]
    return load_dataset(d["id"], split=d["split"])


def load_split(config, split, *, text_only=False):
    d = config["data"]
    if not d.get("explicit_splits"):
        rows = (load_dataset(d["id"], "text_only", split=d["split"]) if text_only
                else load_data(config))
        return selected_rows(rows, split, config)

    if split not in ("train", "validation"):
        raise ValueError("Amazon adaptation only permits train and validation")
    rows = load_dataset(d["id"], "text_only" if text_only else "default",
                        revision=d["revision"], split=split)
    ids = list(rows["row_id"])
    if len(ids) != d["expected_rows"][split] or None in ids or len(set(map(str, ids))) != len(ids):
        raise ValueError(f"{split}: unexpected count or invalid row IDs ({len(ids)} rows)")
    flags = list(rows["claude_unsure"])
    if any(type(flag) is not bool for flag in flags):
        raise ValueError(f"{split}: expected boolean claude_unsure")
    sure = [i for i, flag in enumerate(flags) if flag is False]
    if len(sure) != d["expected_sure"][split]:
        raise ValueError(f"{split}: unexpected claude_unsure=False count {len(sure)}")
    return rows.select(sure) if split == "train" else rows


def class_counts(rows):
    return {field: dict(Counter(rows[field])) for field in ("group6", "group5", "defect",
                                                            "part_scope", "part", "visibility")}


def field(row, name):
    # Support records with either flat annotation columns or nested structures.
    return row.get(name)


def selected_rows(dataset, split, config):
    """Use the established v3 split IDs with v4 data and labels."""
    from datasets import load_dataset

    expected = {
        "train": 881,
        "validation": 100,
        "test": 185,
    }

    if split not in expected:
        raise ValueError(f"Unknown split: {split}")

    v3 = load_dataset(resource(os.environ.get("CLUVI_SPLIT_DATASET", "CluVi-prometheus/cesamard-defect-v3")))
    reference_ids = set(v3[split]["row_id"])

    indices = [
        i for i, row_id in enumerate(dataset["row_id"])
        if row_id in reference_ids
    ]
    selected = dataset.select(indices)

    if len(selected) != expected[split]:
        raise ValueError(
            f"{split}: expected {expected[split]}, got {len(selected)}"
        )

    return selected


def open_images(row, max_images):
    images = row.get("images") or []
    if isinstance(images, dict):
        images = [images]
    out = []
    for item in images[:max_images]:
        if item is None:
            continue
        if isinstance(item, Image.Image):
            image = item
        elif isinstance(item, dict) and item.get("bytes"):
            from io import BytesIO
            image = Image.open(BytesIO(item["bytes"]))
        elif isinstance(item, dict) and item.get("path"):
            image = Image.open(item["path"])
        elif isinstance(item, str):
            image = Image.open(item)
        else:
            raise TypeError(f"Unsupported image representation: {type(item)}")
        out.append(ImageOps.exif_transpose(image).convert("RGB"))
    if not out:
        raise ValueError(f"No usable images for row_id={row.get('row_id')}")
    return out
