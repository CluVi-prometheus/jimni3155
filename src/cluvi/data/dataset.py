import os
from ..core.paths import resource
from PIL import Image, ImageOps
from datasets import load_dataset


def load_data(config):
    d = config["data"]
    return load_dataset(d["id"], split=d["split"])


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
