"""Trainable detector M behind one contract, dispatching on cfg["model"]["arch"]:

  fit(cfg, run_dir, coco, manifest, splits, log_epochs=True)
      Train on splits["train"] image ids (splits["val"] only for per-epoch monitoring) and
      write the final checkpoint to run_dir / CHECKPOINT. `coco` holds every annotation the
      detector may see (in AL: revealed train images plus val); log_epochs sends per-epoch
      metrics to the active W&B run.
  predict(cfg, weights, coco, manifest, image_ids)
      Detection records {"image_id": int, "category_id": int, "bbox": [x, y, w, h],
      "score": float}, bbox in absolute pixels of the original image, origin top-left.
      Ultralytics backends add "class_scores": [float] * nc, the box's per-class scores
      (sigmoid, indexed by manifest yolo_index), for acquisition strategies.

Backends: "yolo" / "rtdetr" use Ultralytics (AGPL-3.0, imported only in this module);
"fasterrcnn" uses torchvision (odal.frcnn, BSD-3).
"""

import tempfile
from pathlib import Path

import yaml

from odal.datasets import link_or_copy, yolo_lines

CHECKPOINT = Path("train/weights/last.pt")
# Per-epoch W&B logging only; the stock on_train_end hook uploads best.pt as an artifact,
# but runs are fixed-epoch and evaluated on the final checkpoint.
WANDB_EPOCH_HOOKS = ("on_pretrain_routine_end", "on_train_epoch_end", "on_fit_epoch_end")


def fit(
    cfg: dict, run_dir: Path, coco: dict, manifest: dict, splits: dict, log_epochs: bool = True
) -> None:
    if cfg["model"]["arch"] == "fasterrcnn":
        from odal import frcnn

        frcnn.fit(cfg, run_dir / CHECKPOINT, coco, manifest, splits, log_epochs)
        return
    from ultralytics.utils.callbacks import wb

    train_args = cfg["train"]
    root = Path(cfg["dataset"]["root"])
    model = _ultralytics_model(cfg["model"]["arch"], cfg["model"]["weights"])

    # Ultralytics silently halves the batch on a first-epoch OOM (and args.yaml keeps the old
    # value); that would change the experiment, so fail instead.
    def require_configured_batch(trainer) -> None:
        if trainer.batch_size != train_args["batch"]:
            raise RuntimeError(
                f"Ultralytics reduced batch {train_args['batch']} -> {trainer.batch_size} after OOM; "
                "set a batch size that fits in memory"
            )

    model.add_callback("on_train_epoch_end", require_configured_batch)
    if log_epochs:
        for event in WANDB_EPOCH_HOOKS:
            model.add_callback(event, wb.callbacks[event])
    # The dataset view is transient and local (outputs/ may be a slow network share).
    with tempfile.TemporaryDirectory(prefix="odal-view-") as view:
        model.train(
            data=str(write_data_yaml(Path(view), root, coco, manifest, splits)),
            project=str(run_dir.resolve()),
            name=CHECKPOINT.parts[0],
            exist_ok=False,
            **train_args,
        )


def predict(
    cfg: dict, weights: Path, coco: dict, manifest: dict, image_ids: list[int]
) -> list[dict]:
    if cfg["model"]["arch"] == "fasterrcnn":
        from odal import frcnn

        return frcnn.predict(cfg, weights, coco, manifest, image_ids)
    root = Path(cfg["dataset"]["root"])
    model = _ultralytics_model(cfg["model"]["arch"], str(weights))
    yolo_to_cat = {c["yolo_index"]: c["category_id"] for c in manifest["classes"]}
    # Explicit device: Ultralytics would otherwise fall back to CPU silently if CUDA is broken.
    args = {**cfg["predict"], "imgsz": cfg["train"]["imgsz"], "device": cfg["train"]["device"]}
    files = {i["id"]: i["file_name"] for i in coco["images"]}
    # A forward hook keeps the head's full per-class scores, which Ultralytics reduces to each
    # box's top score and class; no model code is changed.
    head = model.model.model[-1]
    captured = {}
    hook = head.register_forward_hook(lambda module, inputs, output: captured.update(out=output))
    records = []
    for image_id in image_ids:
        # One image per call keeps the id association explicit; inference cost dominates anyway.
        (res,) = model.predict(str(root / "images" / files[image_id]), verbose=False, **args)
        scores = _class_scores(head, captured["out"], model.predictor.args, res.boxes)
        for (x1, y1, x2, y2), cls, score, vec in zip(
            res.boxes.xyxy.tolist(),
            res.boxes.cls.tolist(),
            res.boxes.conf.tolist(),
            scores.tolist(),
        ):
            records.append(
                {
                    "image_id": image_id,
                    "category_id": yolo_to_cat[int(cls)],
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "score": score,
                    "class_scores": vec,
                }
            )
    hook.remove()
    return records


def _class_scores(head, output, args, boxes):
    """Per-class score vectors (n_boxes, nc) of the boxes Ultralytics kept, from the head output.

    Which anchor (YOLO) or query (RT-DETR) each kept box came from is recovered by re-running the
    library's own selection on the captured tensor with the predictor's arguments; the result
    is checked against the reported scores and classes so an upstream change fails loudly.
    """
    import torch
    from ultralytics.nn.modules.head import Detect
    from ultralytics.utils import nms

    y, raw = output
    if isinstance(head, Detect):
        # One-to-many head + NMS (Ultralytics' default for YOLO26 predict); y is (1, 4 + nc, anchors).
        if head.end2end:
            raise RuntimeError("class_scores supports the NMS path only; got an end-to-end head")
        (_,), (idx,) = nms.non_max_suppression(
            y,
            args.conf,
            args.iou,
            args.classes,
            args.agnostic_nms,
            max_det=args.max_det,
            return_idxs=True,
        )
        vectors = y[0, 4:, idx].T
    else:
        # RTDETRDecoder: raw[1] holds per-layer decoder class logits (layers, 1, queries, nc); its
        # postprocess takes the top-k over (query, class) pairs, so a query can yield several boxes.
        probs = raw[1][-1].sigmoid()
        top, flat = Detect._grouped_topk(probs.flatten(1), y.shape[1], 1)
        query = flat[0][top[0] > args.conf][: args.max_det] // head.nc
        vectors = probs[0, query]
    picked = vectors.gather(1, boxes.cls.long()[:, None]).squeeze(1)
    if len(vectors) != len(boxes) or not torch.equal(picked, boxes.conf):
        raise RuntimeError("Recovered class scores do not match Ultralytics' boxes")
    return vectors


def _ultralytics_model(arch: str, weights: str):
    from ultralytics import RTDETR, YOLO

    return {"yolo": YOLO, "rtdetr": RTDETR}[arch](weights)


def write_data_yaml(view_dir: Path, root: Path, coco: dict, manifest: dict, splits: dict) -> Path:
    """Write an Ultralytics dataset view of {split_name: [image ids]} under view_dir/data/.

    Per split: data/<name>/images/<file_name> links (or copies) of the export's images and
    data/<name>/labels/<file_name>.txt written from `coco`, plus <name>.txt and data.yaml.
    Training therefore sees only the listed images and only the labels in `coco` (in AL, the
    revealed ones), never the export's full labels/ directory; an image without annotations in
    `coco` gets an empty label file (a verified negative). Ultralytics finds labels by replacing
    the last /images/ of the listed path with /labels/, and writes its label cache inside the
    view, so the export stays untouched.
    """
    images = {i["id"]: i for i in coco["images"]}
    yolo_index = {c["category_id"]: c["yolo_index"] for c in manifest["classes"]}
    anns: dict[int, list] = {i: [] for ids in splits.values() for i in ids}
    for a in coco["annotations"]:
        if a["image_id"] in anns:
            anns[a["image_id"]].append(a)
    view = view_dir.resolve() / "data"
    data = {"path": str(view), "names": {c["yolo_index"]: c["name"] for c in manifest["classes"]}}
    for name, ids in splits.items():
        paths = []
        for i in ids:
            img = images[i]
            dst = view / name / "images" / img["file_name"]
            lbl = (view / name / "labels" / img["file_name"]).with_suffix(".txt")
            dst.parent.mkdir(parents=True, exist_ok=True)
            lbl.parent.mkdir(parents=True, exist_ok=True)
            link_or_copy(root / "images" / img["file_name"], dst)
            lbl.write_text(yolo_lines(anns[i], img["width"], img["height"], yolo_index))
            paths.append(f"{dst}\n")
        lst = view_dir / f"{name}.txt"
        lst.write_text("".join(paths))
        data[name] = str(lst.resolve())
    path = view_dir / "data.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path
