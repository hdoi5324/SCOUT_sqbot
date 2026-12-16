"""Squidle+ points <-> COCO.

Coordinates: Squidle+ stores a point's ``x``, ``y`` as fractions of the image width and height,
and its outline (``data.polygon``) as offsets from ``x``, ``y`` in the same fractions. COCO uses
pixels: ``bbox`` = [x, y, w, h] from the top-left corner, ``segmentation`` = [[x1, y1, x2, ...]].
A box drawn in Squidle+ is a 4-corner outline, so every outline is kept as a polygon and its
extent as the box; M trains on the boxes.

Categories are Squidle+ label ids. The class list is append-only (a new label gets the next
``yolo_index``), so a label keeps its detector output index across rounds.
"""

from __future__ import annotations


def point_polygon(point: dict, width: int, height: int) -> list[list[float]] | None:
    """A base-set point's outline in pixels, or None for a point without one."""
    offsets = (point.get("data") or {}).get("polygon")
    if not offsets:
        return None
    x, y = point["x"], point["y"]
    return [[(x + dx) * width, (y + dy) * height] for dx, dy in offsets]


def add_classes(classes: list[dict], labels: dict[int, str]) -> list[dict]:
    """`classes` (manifest form: category_id, name, yolo_index) plus any label in `labels`
    (label id -> name) not yet in it, appended in label id order."""
    known = {c["category_id"] for c in classes}
    new = [i for i in sorted(labels) if i not in known]
    return classes + [
        {"category_id": i, "name": labels[i], "yolo_index": len(classes) + n}
        for n, i in enumerate(new)
    ]


def to_coco(
    images: list[dict], points: dict[int, list[dict]], classes: list[dict]
) -> tuple[dict, dict]:
    """COCO from the object annotations of `images` (id = media id, file_name, width, height).

    `points[media id]` holds the base-set points as ``/api/media/<id>/annotations/<base set>``
    returns them; whole-image points (no x, y) are skipped. Every label must be in `classes`.
    Returns (coco, skipped): counts of points left out because they have no outline or no label.
    A point with more than one base-set annotation is ambiguous, so it raises."""
    categories = {c["category_id"] for c in classes}
    annotations, skipped = [], {"no_outline": 0, "no_label": 0}
    for img in images:
        for p in points.get(img["id"], []):
            if p.get("x") is None or p.get("y") is None:
                continue
            labels = p.get("annotations") or []
            if len(labels) != 1:
                raise ValueError(f"point {p.get('id')}: {len(labels)} base-set annotations")
            label = labels[0].get("label_id")
            poly = point_polygon(p, img["width"], img["height"])
            if poly is None or label is None:
                skipped["no_outline" if poly is None else "no_label"] += 1
                continue
            if label not in categories:
                raise ValueError(f"point {p.get('id')}: label {label} is not in the class list")
            xs, ys = [q[0] for q in poly], [q[1] for q in poly]
            x0, y0 = max(min(xs), 0.0), max(min(ys), 0.0)
            x1, y1 = min(max(xs), img["width"]), min(max(ys), img["height"])
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": img["id"],
                    "category_id": label,
                    "bbox": [x0, y0, x1 - x0, y1 - y0],
                    "area": (x1 - x0) * (y1 - y0),
                    "segmentation": [[v for q in poly for v in q]],
                    "iscrowd": 0,
                }
            )
    categories_out = [{"id": c["category_id"], "name": c["name"]} for c in classes]
    return {"images": images, "annotations": annotations, "categories": categories_out}, skipped


def suggestions(records: list[dict], threshold: float) -> dict[int, list[dict]]:
    """M's prediction records (COCO results: image_id, category_id, bbox, score) at or above
    `threshold`, per image, as outlines for the suggestion set: the box's corners in pixels, a
    closed ring as the sqbot detectors write them."""
    out: dict[int, list[dict]] = {}
    for rec in records:
        if rec["score"] < threshold:
            continue
        x, y, w, h = rec["bbox"]
        x0, y0, x1, y1 = int(x), int(y), int(x + w), int(y + h)
        ring = [[x0, y0], [x0, y1], [x1, y1], [x1, y0], [x0, y0]]
        out.setdefault(rec["image_id"], []).append(
            {"polygon": ring, "label_id": rec["category_id"], "score": rec["score"]}
        )
    return out
