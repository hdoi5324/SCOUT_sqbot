"""COCO-protocol evaluation (pycocotools) of detection records on one split of an export.

Reported metrics always come from here, not from Ultralytics' internal validator, so every
detector and every AL arm is scored identically.
"""

import argparse
import contextlib
import io
import json
import time
from pathlib import Path

import numpy as np
import yaml
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from odal import detector
from odal.cli import write_invocation
from odal.datasets import load_export

STAT_NAMES = [
    "mAP50_95", "mAP50", "mAP75", "mAP_small", "mAP_medium", "mAP_large",
    "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large",
]  # fmt: skip


def coco_metrics(
    coco: dict, records: list[dict], image_ids: list[int], conf_threshold: float | None = None
) -> dict:
    """COCO bbox metrics over `image_ids` (all must be ground-truth images).

    Adds per-class AP/AR, AR at IoU 0.5 (AR50@100), and precision/recall/F1 at one global
    confidence threshold (see `operating_point`). conf_threshold=None selects the F1-optimal
    threshold on these records: do that on val, then pass the val threshold for test.
    """
    if not records:
        raise ValueError("No detections to evaluate")
    ids = set(image_ids)
    if stray := {r["image_id"] for r in records} - ids:
        raise ValueError(f"Detections for {len(stray)} images outside the evaluated split")
    gt = COCO()
    gt.dataset = {
        "images": [i for i in coco["images"] if i["id"] in ids],
        "annotations": [a for a in coco["annotations"] if a["image_id"] in ids],
        "categories": coco["categories"],
    }
    with contextlib.redirect_stdout(io.StringIO()):
        gt.createIndex()
        ev = COCOeval(gt, gt.loadRes(records), "bbox")
        ev.params.imgIds = sorted(ids)
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    metrics = dict(zip(STAT_NAMES, (float(s) for s in ev.stats)))
    # precision: [IoU thresholds, recall points, classes, areas, maxDets]
    # recall:    [IoU thresholds, classes, areas, maxDets]; area index 0 = all, maxDets -1 = 100
    precision = ev.eval["precision"][:, :, :, 0, -1]
    recall = ev.eval["recall"][:, :, 0, -1]
    metrics["AR50@100"] = _mean_valid(recall[0])
    for k, cat in enumerate(coco["categories"]):
        name = cat["name"]
        metrics[f"AP50_95/{name}"] = _mean_valid(precision[:, :, k])
        metrics[f"AP50/{name}"] = _mean_valid(precision[0, :, k])
        metrics[f"AR100/{name}"] = _mean_valid(recall[:, k])
        metrics[f"AR50@100/{name}"] = _mean_valid(recall[0, k])
    return metrics | operating_point(
        ev, {c["id"]: c["name"] for c in coco["categories"]}, conf_threshold
    )


def _mean_valid(x: np.ndarray) -> float:
    """Mean over entries != -1 (pycocotools' marker for classes without ground truth)."""
    x = np.asarray(x)
    return float(x[x > -1].mean()) if (x > -1).any() else float("nan")


def operating_point(ev: COCOeval, names: dict, threshold: float | None) -> dict:
    """Precision, recall and F1 of detections scoring >= one global confidence threshold.

    Matching is pycocotools' greedy class-aware matching at IoU 0.5 (top 100 detections per
    image), so recall here is the fraction of ground-truth instances a deployed model reporting
    detections above the threshold would find.
    """
    all_area = ev.params.areaRng[0]
    scores, tp, cats, gt_counts = [], [], [], {}
    for e in ev.evalImgs:
        if e is None or e["aRng"] != all_area:
            continue
        keep = ~np.asarray(e["dtIgnore"][0], dtype=bool)
        scores.append(np.asarray(e["dtScores"])[keep])
        tp.append(np.asarray(e["dtMatches"][0])[keep] > 0)
        cats.append(np.full(keep.sum(), e["category_id"]))
        n_gt = int((~np.asarray(e["gtIgnore"], dtype=bool)).sum())
        gt_counts[e["category_id"]] = gt_counts.get(e["category_id"], 0) + n_gt
    scores, tp, cats = np.concatenate(scores), np.concatenate(tp), np.concatenate(cats)
    if threshold is None:
        order = np.argsort(-scores, kind="stable")
        ctp = np.cumsum(tp[order])
        f1 = 2 * ctp / (np.arange(1, len(order) + 1) + sum(gt_counts.values()))
        threshold = float(scores[order][np.argmax(f1)])

    def prf(mask: np.ndarray, n_gt: int) -> tuple[float, float, float]:
        sel = mask & (scores >= threshold)
        n_tp = int(tp[sel].sum())
        p = n_tp / int(sel.sum()) if sel.any() else float("nan")
        r = n_tp / n_gt if n_gt else float("nan")
        return p, r, (2 * p * r / (p + r) if p + r > 0 else 0.0)

    out = {"conf_threshold": threshold}
    out["P@thr"], out["R@thr"], out["F1@thr"] = prf(np.ones_like(tp), sum(gt_counts.values()))
    for cat_id, name in names.items():
        p, r, _ = prf(cats == cat_id, gt_counts.get(cat_id, 0))
        out[f"P@thr/{name}"], out[f"R@thr/{name}"] = p, r
    return out


def iou_xywh(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between every box of a [N, 4] and b [M, 4], COCO [x, y, w, h] -> [N, M]."""
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, :2] + a[:, None, 2:], b[None, :, :2] + b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(axis=2)
    union = a[:, 2:].prod(axis=1)[:, None] + b[:, 2:].prod(axis=1)[None, :] - inter
    return inter / np.maximum(union, 1e-9)


def match_boxes(preds: list[dict], gts: list[dict], iou_thr: float = 0.5) -> list[tuple]:
    """Class-agnostic one-to-one matching of one image's boxes, greedy in score order as in
    COCO evaluation: each prediction, highest score first, takes the unmatched ground-truth box
    of highest IoU >= iou_thr. Returns (pred index, gt index, IoU) for every match; unmatched
    indices are those not listed. Classes are left to the caller (shared by the
    annotation-effort analysis and, later, QBC; docs/P_Integration_Plan.md)."""
    if not preds or not gts:
        return []
    iou = iou_xywh(
        np.array([p["bbox"] for p in preds], float), np.array([g["bbox"] for g in gts], float)
    )
    taken = np.zeros(len(gts), bool)
    matches = []
    for i in sorted(range(len(preds)), key=lambda i: -preds[i]["score"]):
        row = np.where(taken, -1.0, iou[i])
        j = int(row.argmax())
        if row[j] >= iou_thr:
            taken[j] = True
            matches.append((i, j, float(row[j])))
    return matches


def predict_and_evaluate(run_dir: Path, split: str, dataset_root: Path | None = None) -> dict:
    """Predict with the run's final checkpoint on `split` and write predictions/metrics files.

    dataset_root overrides the run's recorded dataset.root when the export has moved.
    """
    pred_path, metrics_path = (
        run_dir / f"predictions_{split}.json",
        run_dir / f"metrics_{split}.json",
    )
    if pred_path.exists() or metrics_path.exists():
        raise SystemExit(f"{pred_path} or {metrics_path} already exists; refusing to overwrite")
    cfg = yaml.safe_load((run_dir / "config_resolved.yaml").read_text())
    if dataset_root:
        cfg["dataset"]["root"] = str(dataset_root)
    coco, manifest = load_export(Path(cfg["dataset"]["root"]))
    image_ids = manifest["splits"][split]
    weights = run_dir / detector.CHECKPOINT

    t0 = time.perf_counter()
    records = detector.predict(cfg, weights, coco, manifest, image_ids)
    seconds = time.perf_counter() - t0
    # The operating threshold is always chosen on val and carried unchanged to test.
    threshold = None
    if split == "test":
        val_records = json.loads((run_dir / "predictions_val.json").read_text())
        threshold = coco_metrics(coco, val_records, manifest["splits"]["val"])["conf_threshold"]
    metrics = {"split": split, "checkpoint": str(weights), "num_images": len(image_ids)}
    metrics |= coco_metrics(coco, records, image_ids, threshold)
    metrics["predict_seconds"] = seconds
    pred_path.write_text(json.dumps(records))
    metrics_path.write_text(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    p = argparse.ArgumentParser(description="Predict and evaluate a trained run on one split")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--split", required=True, choices=["val", "test"])
    p.add_argument(
        "--dataset-root", type=Path, help="override the run's dataset.root (moved export)"
    )
    args = p.parse_args()
    metrics = predict_and_evaluate(args.run_dir, args.split, args.dataset_root)
    write_invocation(args.run_dir, args, f"run_invocation_evaluate_{args.split}.json")
    print(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
