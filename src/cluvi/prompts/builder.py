import json
from pathlib import Path
from string import Template

from ..core.common import GROUP_DEFECTS, part_options

PROMPT = Path(__file__).with_name("vlm_v1_1.txt")


def instruction(row):
    return Template(PROMPT.read_text(encoding="utf-8")).substitute(
        taxonomy=json.dumps(GROUP_DEFECTS),
        parts=json.dumps(part_options(row.get("domain"))),
        domain=row.get("domain") or "",
        title=row.get("title") or "",
        review=str(row.get("review") or "")[:2000],
    )


def target(row, sizes):
    from ..core.coordinates import pixel_boxes
    boxes = pixel_boxes(row.get("boxes") or [], sizes)
    return json.dumps({
        "group6": row.get("group6"),
        "defect": row.get("defect"),
        "part_scope": row.get("part_scope"),
        "part": row.get("part"),
        "visibility": row.get("visibility"),
        "boxes": boxes if row.get("visibility") == "localized" else [],
    }, ensure_ascii=False, separators=(",", ":"))


def messages(row, images, answer=None):
    content = [{"type": "image", "image": image} for image in images]
    content.append({"type": "text", "text": instruction(row)})
    result = [{"role": "user", "content": content}]
    if answer is not None:
        result.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return result
