import hashlib
import json
from pathlib import Path

import yaml
import os
from .paths import repo_path, resource

GROUP_DEFECTS = {
    "damage": ["tear_hole", "crush_break", "opened_tampered", "scratch"],
    "manufacturing": ["material", "color", "stitching", "assembly", "display", "print"],
    "contamination": ["pest", "stain_dirt", "mold_spoil", "foreign_object"],
    "function": ["malfunction", "performance", "fit_size", "design_usability"],
    "not_as_described": ["counterfeit_wrong", "missing", "used", "label_expiry"],
    "non_visual": ["price", "service", "taste_smell", "vague", "content"],
}
SCOPES = ["product", "packaging", "accessory", "label_doc", "none", "other"]
VISIBILITY = ["localized", "diffuse", "not_visible"]


def load_config(path):
    with repo_path(path).open(encoding="utf-8") as f:
        config = yaml.safe_load(f)
    config["model"]["id"] = resource(os.environ.get("CLUVI_MODEL", config["model"]["id"]))
    config["data"]["id"] = resource(os.environ.get("CLUVI_DATASET", config["data"]["id"]))
    return config


def fingerprint(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]


def dump_json(path, obj):
    path = repo_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def json_object(text):
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.split("\n", 1)[-1][:-3].strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


PRODUCT_PARTS = {
    "books": ["cover", "corner", "spine_binding", "pages", "print_surface"],
    "fashion": ["body_fabric", "seam", "pocket", "sleeve", "collar", "fastener", "print_deco", "lining", "hem"],
    "electronics": ["housing", "display", "camera", "battery", "port", "button", "audio", "internal", "software"],
    "edible": ["contents", "container"],
}


def part_options(domain):
    key = str(domain).lower().strip()
    product = PRODUCT_PARTS.get(key, [])
    return {
        "product": product + ["whole"],
        "packaging": ["outer_box", "product_package", "seal"],
        "accessory": ["charger_cable", "other_accessory"],
        "label_doc": ["label", "manual"],
        "none": ["none"], "other": ["other"],
    }


def normalize_prediction(obj, domain=None):
    obj = obj if isinstance(obj, dict) else {}
    group, defect = obj.get("group6"), obj.get("defect")
    scope, vis, part = obj.get("part_scope"), obj.get("visibility"), obj.get("part")
    group = group if isinstance(group, str) and group in GROUP_DEFECTS else None
    scope = scope if scope in SCOPES else None
    allowed = part_options(domain) if domain is not None else {}
    boxes = obj.get("boxes")
    return {
        "group6": group,
        "defect": defect if defect in GROUP_DEFECTS.get(group, []) else None,
        "part_scope": scope,
        "part": part if part in allowed.get(scope, []) else None,
        "visibility": vis if vis in VISIBILITY else None,
        "boxes": boxes if isinstance(boxes, list) else [],
    }
