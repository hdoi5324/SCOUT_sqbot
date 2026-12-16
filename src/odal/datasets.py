"""Canonical dataset export and frozen train/val/test splits.

Export layout (``datasets/<name>/<version>/``, local: training reads it every epoch)::

    annotations.json     COCO GT for every image in every split; image ids are 1..N,
                         ``file_name`` is relative to ``images/``
    images/<src_split>/  original images (hard-linked or copied, never modified)
    labels/<src_split>/  YOLO txt labels derived from annotations.json (Ultralytics finds
                         them by replacing ``/images/`` with ``/labels/`` in the image path)
    split_manifest.json  class mapping, image ids per split, SHA-256 per image file
    provenance.json      sources and split method
    run_invocation.json

Boxes are COCO ``[x, y, w, h]`` in absolute pixels with the origin at the top-left corner.
Splits are logical (id lists); a training subset is a list of ids, never a copy of files.
"""

import argparse
import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

from odal.cli import write_invocation


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def yolo_lines(anns: list[dict], width: int, height: int, yolo_index: dict[int, int]) -> str:
    lines = []
    for a in anns:
        x, y, w, h = a["bbox"]
        if w <= 0 or h <= 0 or x < -1 or y < -1 or x + w > width + 1 or y + h > height + 1:
            raise ValueError(f"Box {a['bbox']} outside image {width}x{height} (ann id {a['id']})")
        cx, cy = (x + w / 2) / width, (y + h / 2) / height
        lines.append(
            f"{yolo_index[a['category_id']]} {cx:.6f} {cy:.6f} {w / width:.6f} {h / height:.6f}"
        )
    return "\n".join(lines) + ("\n" if lines else "")


def link_or_copy(src: Path, dst: Path) -> None:
    """Hard link when on the same filesystem (no extra space); identical bytes either way."""
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def load_source(ann_path: Path, images_dir: Path, source_split: str) -> tuple[list, list, list]:
    # Opened as bytes: json detects the encoding (UDD's files are not plain UTF-8 text).
    coco = json.loads(ann_path.read_bytes())
    names = Counter(i["file_name"] for i in coco["images"])
    if dupes := [n for n, c in names.items() if c > 1]:
        raise SystemExit(f"{ann_path}: duplicate file_name entries {dupes[:5]}")
    for img in coco["images"]:
        if not (images_dir / img["file_name"]).is_file():
            raise SystemExit(f"Missing image {images_dir / img['file_name']}")
        img["source_split"] = source_split
    return coco["images"], coco["annotations"], coco["categories"]


def summarize(coco: dict, splits: dict[str, list[int]]) -> dict:
    names = {c["id"]: c["name"] for c in coco["categories"]}
    split_of = {i: s for s, ids in splits.items() for i in ids}
    boxes = Counter((split_of[a["image_id"]], names[a["category_id"]]) for a in coco["annotations"])
    return {
        s: {"images": len(ids), "boxes": {n: boxes[(s, n)] for n in names.values()}}
        for s, ids in splits.items()
    }


def prepare(args: argparse.Namespace) -> None:
    out = args.out
    if out.exists():
        raise SystemExit(f"{out} exists; dataset exports are immutable, choose a new version")

    sources = {
        "train": (args.train_json, args.train_images),
        "test": (args.test_json, args.test_images),
    }
    images, annotations, categories = [], [], None
    for split, (ann_path, img_dir) in sources.items():
        imgs, anns, cats = load_source(ann_path, img_dir, split)
        if categories is not None and cats != categories:
            raise SystemExit("train and test category lists differ")
        categories = cats
        remap = {}
        for img in sorted(imgs, key=lambda i: i["file_name"]):
            new_id = len(images) + 1
            remap[img["id"]] = new_id
            images.append(
                {
                    "id": new_id,
                    "file_name": f"{split}/{img['file_name']}",
                    "width": img["width"],
                    "height": img["height"],
                    "source_split": split,
                    "source_image_id": img["id"],
                }
            )
        for a in anns:
            annotations.append({**a, "id": len(annotations) + 1, "image_id": remap[a["image_id"]]})
    categories = sorted(categories, key=lambda c: c["id"])
    yolo_index = {c["id"]: k for k, c in enumerate(categories)}
    src_dir = {s: d for s, (_, d) in sources.items()}

    def src_path(img: dict) -> Path:
        return src_dir[img["source_split"]] / Path(img["file_name"]).name

    train_ids = [i["id"] for i in images if i["source_split"] == "train"]
    rng = np.random.default_rng(args.seed)
    val_ids = set(
        rng.choice(train_ids, round(args.val_fraction * len(train_ids)), replace=False).tolist()
    )
    splits = {
        "train": [i for i in train_ids if i not in val_ids],
        "val": sorted(val_ids),
        "test": [i["id"] for i in images if i["source_split"] == "test"],
    }

    coco = {"images": images, "annotations": annotations, "categories": categories}
    anns_by_image: dict[int, list] = {i["id"]: [] for i in images}
    for a in annotations:
        anns_by_image[a["image_id"]].append(a)

    print(f"Writing export to {out} ...")
    file_hashes = {}
    for img in images:
        dst = out / "images" / img["file_name"]
        lbl = (out / "labels" / img["file_name"]).with_suffix(".txt")
        dst.parent.mkdir(parents=True, exist_ok=True)
        lbl.parent.mkdir(parents=True, exist_ok=True)
        link_or_copy(src_path(img), dst)
        lbl.write_text(
            yolo_lines(anns_by_image[img["id"]], img["width"], img["height"], yolo_index)
        )
        file_hashes[img["file_name"]] = sha256(dst)

    (out / "annotations.json").write_text(json.dumps(coco))
    manifest = {
        "name": args.name,
        "classes": [
            {"category_id": c["id"], "name": c["name"], "yolo_index": yolo_index[c["id"]]}
            for c in categories
        ],
        "splits": splits,
        "counts": summarize(coco, splits),
        "sha256": file_hashes,
    }
    (out / "split_manifest.json").write_text(json.dumps(manifest, indent=1))
    provenance = {
        "sources": {
            s: {"annotations": str(a), "annotations_sha256": sha256(a), "images": str(d)}
            for s, (a, d) in sources.items()
        },
        "split_method": {
            "test": "source test split, unchanged",
            "val": "uniform random sample of source train images (numpy default_rng)",
            "val_fraction": args.val_fraction,
            "seed": args.seed,
        },
    }
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2))
    write_invocation(out, args)
    print(json.dumps(manifest["counts"], indent=1))


def load_export(root: Path) -> tuple[dict, dict]:
    """Return (coco ground truth, split manifest) for an export directory."""
    return json.loads((root / "annotations.json").read_text()), json.loads(
        (root / "split_manifest.json").read_text()
    )


def main() -> None:
    p = argparse.ArgumentParser(
        description="Export a COCO train/test dataset with a frozen val split"
    )
    p.add_argument("--name", required=True)
    p.add_argument("--train-json", type=Path, required=True)
    p.add_argument("--train-images", type=Path, required=True)
    p.add_argument("--test-json", type=Path, required=True)
    p.add_argument("--test-images", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="e.g. datasets/udd/v1")
    p.add_argument("--val-fraction", type=float, required=True)
    p.add_argument("--seed", type=int, required=True)
    prepare(p.parse_args())


if __name__ == "__main__":
    main()
