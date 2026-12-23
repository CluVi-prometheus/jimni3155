import math


def image_sizes(inputs, processor):
    patch = processor.image_processor.patch_size
    return [(int(w) * patch, int(h) * patch)
            for _, h, w in inputs["image_grid_thw"].tolist()]


def pixel_boxes(boxes, sizes):
    result = []
    for box in boxes:
        i = box["image_index"]
        if not 0 <= i < len(sizes):
            raise ValueError(f"Ground truth image {i} not included in input")
        w, h = sizes[i]
        result.append({**box, "bbox": [round(v * s) for v, s in zip(box["bbox"], (w,h,w,h))]})
    return result


def normalized_boxes(boxes, sizes):
    result = []
    for box in boxes:
        if not isinstance(box, dict):
            result.append(None)
            continue
        i, coords = box.get("image_index"), box.get("bbox")
        if (type(i) is not int or not 0 <= i < len(sizes)
                or not isinstance(coords, list) or len(coords) != 4
                or not all(type(v) in (int,float) and math.isfinite(v) for v in coords)
                or box.get("target") not in ("defect", "evidence")):
            result.append(None)
            continue
        w,h = sizes[i]
        a = [v/s for v,s in zip(coords,(w,h,w,h))]
        if not (0 <= a[0] < a[2] <= 1 and 0 <= a[1] < a[3] <= 1):
            result.append(None)
            continue
        result.append({**box, "bbox": a})
    return result
