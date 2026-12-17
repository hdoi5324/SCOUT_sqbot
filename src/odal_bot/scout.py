"""SCOUT (Suggests Candidates Of Unlabelled images To annotate): one run is one active-learning
round on an annotation set (docs/Squidle_Plan.md, phase D).

A run reads every image's state from the base set (U, S, L, and X: excluded by relabelling its
whole-image annotation with ``excluded_label_id``, eg: *Unscorable*; ``bots.al_state``). While any image is
S, the round is still being reviewed and the run only reports. Otherwise it downloads the L and U
images (sqapi, cached by media id), exports L's annotations (``odal_squidle.coco``) and runs
``odal.al.deploy_round``: train M on L, predict U, select the next images. It then writes M's
boxes on the selected images to a new suggestion set for the round ("SCOUT round N", made only
when there are suggestions) and, last, flags those images (S) in the base set, so a failed run
never leaves flagged images without suggestions. Round 0 selects at random,
with no suggestions. An L image with an object annotation flagged for review is held out of
training until the flag is cleared (it doesn't hold up the round).

An optional reference test set T (``test_set_id``, an ordinary annotation set with its own media
collection, every image fully annotated for M's classes, empty images included) is read by a
second pass of the media loop. Its images are excluded from L and U if they are also in the base
set's collection, and each new M is scored on it, on M's classes only. T is the framework's
holdout set (``validation: {method: holdout_set}``, ``sqbot_framework.validation``): kept in the
registry's settings between runs, checked that the user who started the run can view it, and
recorded on each round's card as its ``evaluation``.

The run directory (``store_dir``/<host>/<base set id>) has a simulation run's layout
(``rounds/rNN``) plus ``scout.json``: the class list (append-only) and each round whose writes
finished, with the scores on T of the model that selected it. Each round is also a version in the
framework's registry (``round-N``: the detector that picked it, its card and the status note: the
dashboard's Versions panel); a preview uses the active one.
"""

from __future__ import annotations

import datetime as dt
import html
import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import torch
import yaml
from bots.al_state import L, S, U, X, image_state, mark_selected
from PIL import Image
from shapely.geometry import Polygon
from sqbot_framework.apply import post_new_points
from sqbot_framework.context import AnnotationContext, AnnotationCounts
from sqbot_framework.dry_run import DryRunAPI
from sqbot_framework.matching import polygon_iou
from sqbot_framework.media_annotator import MediaAnnotator
from sqbot_framework.provenance import provenance
from sqbot_framework.registry import Registry
from sqbot_framework.store import OverlayStore
from sqbot_framework.validation import (
    check_can_view,
    evaluation_record,
    kept_set_ids,
    label_snapshot,
    parse_set_ids,
)

from odal import detector
from odal.al import deploy_round
from odal.datasets import sha256
from odal_squidle.coco import add_classes, suggestions, to_coco

PACKAGE = Path(__file__).parent  # SCOUT's method config ships here (package data)

# Read by export: what the per-image reads give (/api/media/<id>/annotations/<set>), as points.
# Annotation `data` carries the record: a flag's round ({"al": {"round": N}}) and a box's bot
# stamp ({"bot": {"model", "version"}}); `comment` is only for people.
EXPORT_COLUMNS = [
    "id",
    "label.id",
    "needs_review",
    "likelihood",
    "data",
    "point.id",
    "point.x",
    "point.y",
    "point.polygon",
    "point.media.id",
]
MEDIA_COLUMNS = ["id", "key", "path_best", "timestamp_start"]


def export_points(rows: list[dict]) -> dict[int, list[dict]]:
    """An annotation set export's rows (one per annotation) as each media item's points, in the
    form ``/api/media/<id>/annotations/<set>`` returns them: ``id, x, y, data.polygon`` (offsets
    from x, y) and ``annotations`` (``label_id, needs_review, likelihood, data``); a whole-image
    point has no x, y."""
    points: dict[int, dict[int, dict]] = {}
    for a in rows:
        p = a["point"]
        point = points.setdefault(p["media"]["id"], {}).setdefault(
            p["id"],
            {
                "id": p["id"],
                "x": p.get("x"),
                "y": p.get("y"),
                "data": {"polygon": p["polygon"]} if p.get("polygon") else {},
                "annotations": [],
            },
        )
        point["annotations"].append(
            {
                "id": a["id"],
                "label_id": (a.get("label") or {}).get("id"),
                "needs_review": a.get("needs_review", False),
                "likelihood": a.get("likelihood"),
                "data": a.get("data") or {},
            }
        )
    return {m: list(pts.values()) for m, pts in points.items()}


def round_card(entry: dict, classes: list[dict], created_at: str, created_by: int | None) -> dict:
    """A round (scout.json's entry) as its registry version's card: ``summary`` is the Versions
    panel's columns."""
    trained, test = entry.get("trained_on"), entry.get("test") or {}
    suggested = entry.get("suggested_boxes")
    if suggested is not None and entry.get("suggest_threshold") is not None:
        suggested = f"{suggested} (at {entry['suggest_threshold']:g})"
    summary = {
        "Picked": len(entry["media_ids"]),
        "Detector": entry.get("detector"),
        "Trained on": trained and f"{trained['images']} ({trained['boxes']} boxes)",
        "Suggested": suggested,
        "Test set": entry.get("test_set_id"),
        "Test mAP50": test.get("mAP50"),
        "mAP50-95": test.get("mAP50_95"),
    }
    evaluation = None  # round 0 has no detector to score
    if test:
        evaluation = evaluation_record(
            "holdout_set",
            {"mAP50": test["mAP50"], "mAP50-95": test["mAP50_95"]},
            set_id=entry["test_set_id"],
            labels=test.get("labels"),
            snapshot=test.get("snapshot"),
        )
    elif trained:
        evaluation = evaluation_record("holdout_set", reason="no test set")
    return {
        "created_at": created_at,
        "created_by": created_by,
        "summary": summary,
        "evaluation": evaluation,
        "round": entry,
        "classes": classes,
    }


def save_round(
    registry,
    entry: dict,
    classes: list[dict],
    weights: Path | None,
    created_at: str,
    created_by: int | None,
) -> None:
    """Save a round as version ``round-N`` (with its detector's weights, from round 1), make it
    active unless the active round's detector scored better (``kept_active``) and set the status
    note on what to do next. Returns why the active round was kept, or None."""
    r = entry["round"]
    version = f"round-{r}"
    files = {"weights.pt": weights} if weights else None
    with registry.lock():
        active = registry.active
        kept = kept_active(entry, registry.card(active)["round"]) if active else None
        registry.save(round_card(entry, classes, created_at, created_by), files, version=version)
        if kept is None:
            registry.activate(version, f"round {r} picked")
        registry.set_status(
            f"Round {r}: {len(entry['media_ids'])} images flagged for review on "
            f"{created_at[:16].replace('T', ' ')} UTC. Once they're all reviewed (flags cleared), "
            f"launch SCOUT for round {r + 1}; until then a run only reports how many are left. "
            "Classes: "
            + ", ".join(c["name"] for c in classes)
            + "."
            + (f" {kept}." if kept else "")
        )
    return kept


def kept_active(entry: dict, active: dict) -> str | None:
    """Why the active round stays active in place of the new round ``entry`` (None: the new one
    becomes active). Only when both were scored on the same test set and the new detector's mean
    AP50 over the classes both learned (classes with test boxes) is lower: a new class doesn't
    pull the comparison down. Selection always uses the new detector; this decides which one
    previews use."""
    new, old = entry.get("test") or {}, active.get("test") or {}
    if not new or not old or entry.get("test_set_id") != active.get("test_set_id"):
        return None
    shared = sorted(
        c
        for c in set(new["AP50"]) & set(old["AP50"])
        if np.isfinite(new["AP50"][c]) and np.isfinite(old["AP50"][c])
    )
    if not shared:
        return None
    n, o = (float(np.mean([ap[c] for c in shared])) for ap in (new["AP50"], old["AP50"]))
    if n >= o:
        return None
    return (
        f"Round {entry['round']}'s detector scored mean AP50 {n:.3f} on {', '.join(shared)}, "
        f"below round {active['round']}'s {o:.3f}: round {active['round']} stays active "
        "(previews use it)"
    )


def _shape(ring: list[list[float]]) -> Polygon:
    """An outline as a valid shapely polygon (a self-crossing outline is repaired)."""
    shape = Polygon(ring)
    return shape if shape.is_valid else shape.buffer(0)


class Scout(MediaAnnotator):
    def __init__(
        self,
        odal_config: str,
        assessed_label_id: int,
        store_dir: str = ".odal",
        round_size: int | None = None,
        round0_size: int | None = None,
        test_set_id: int | str | None = None,
        excluded_label_id: int | None = None,
        suggest_threshold: float | None = None,
        p_threshold: float | None = None,
        mode: str = "train",
        detector: str = "yolo26s",
        **annotator_args,
    ):
        """`odal_config`: the method (detector, training, selection, suggestion threshold), a
        path relative to this package (eg: ``scout_cus.yaml``); its pretrained weights are the
        runbot.yaml's ``weights`` (``self.weights``, fetched into the model store when first used):
        one per detector, by its name (eg: ``yolo26s``), and ``segmenter`` (SAM3, round 0's
        suggestions); `detector`: which of the config's ``detectors`` this run trains (each round
        records its own);
        `assessed_label_id`: the label of the
        whole-image annotation that marks an image S (eg: *Image assessed*); `round_size`:
        overrides the config's round size from round 1; `round0_size`: round 0's; `test_set_id`: the optional reference test set T,
        kept for the annotation set (blank keeps it, an id replaces it, ``none`` clears it);
        `excluded_label_id`: a whole-image label that leaves an image out (X), flagged or not;
        `suggest_threshold`: overrides the config's suggestion threshold (M's boxes at or above
        it are suggested; test-set precision and recall are reported at it); `p_threshold`:
        overrides the config's threshold for round 0's SAM3-FSOD suggestions; `mode`: ``train``
        (a round) or ``predict`` (the active round's detector suggests boxes on every U image;
        nothing is trained, picked or flagged)."""
        super().__init__(**annotator_args)
        if mode not in ("train", "predict"):
            raise ValueError(f"mode must be train or predict, not {mode!r}")
        self.mode = mode
        path = Path(odal_config)
        self.cfg = yaml.safe_load((path if path.is_absolute() else PACKAGE / path).read_text())
        if detector not in self.cfg["detectors"]:
            raise ValueError(
                f"detector must be one of {list(self.cfg['detectors'])}, not {detector!r}"
            )
        self.detector = detector
        if round_size:
            self.cfg["al"]["acquisition"]["size"] = int(round_size)
        if round0_size:
            self.cfg["al"]["initial"]["size"] = int(round0_size)
        if suggest_threshold is not None:
            if not 0 < float(suggest_threshold) < 1:
                raise ValueError(f"suggest_threshold {suggest_threshold} must be between 0 and 1")
            self.cfg["suggest"]["threshold"] = float(suggest_threshold)
        if p_threshold is not None:
            if not 0 < float(p_threshold) < 1:
                raise ValueError(f"p_threshold {p_threshold} must be between 0 and 1")
            self.cfg["p"]["threshold"] = float(p_threshold)
        self.assessed_label_id = int(assessed_label_id)
        self.store = Path(store_dir)
        self.test_choice = parse_set_ids(test_set_id)  # None: the kept one
        self.test_set_id: int | None = None
        self.excluded_label_id = int(excluded_label_id) if excluded_label_id else None
        self._test_pass = False  # True while the media loop runs over T

    def annotate_media_list(self, annotation_set_data, page=1, results_per_page=500):
        """The framework's media loop, but read by two exports (the media collection's media and
        the set's annotations: seconds, where a request per image takes minutes), then the same
        hooks: ``on_media_points`` per media item and ``on_media_loop_end``. SCOUT downloads
        images itself, so the loop has nothing else to do. A preview keeps the framework's loop
        (its sample of a few images)."""
        if self.preview:
            return super().annotate_media_list(annotation_set_data, page, results_per_page)
        set_id = int(annotation_set_data["id"])
        collection = int(annotation_set_data["media_collection"]["id"])
        ctx = AnnotationContext(
            annotation_set_id=set_id,
            base_annotation_set_id=int(annotation_set_data.get("parent_id") or set_id),
            media_collection_id=collection,
        )
        self.on_annotation_start(ctx)
        try:
            media = self.sqapi.export(
                "/api/media_collection/{id}/export", id=collection, include_columns=MEDIA_COLUMNS
            )
            media = media.execute().json()["objects"]
            rows = self.sqapi.export(
                "/api/annotation_set/{id}/export",
                id=ctx.base_annotation_set_id,
                include_columns=EXPORT_COLUMNS,
            )
            points = export_points(rows.execute().json()["objects"])
            for m in media:
                self.on_media_points(m, points.get(m["id"], []), [])
            counts = AnnotationCounts(
                media=len(media), points=sum(len(points.get(m["id"], [])) for m in media)
            )
            self.log.info("Read %s media items, %s points (export)", counts.media, counts.points)
            self.on_media_loop_end(ctx)
            return counts.as_dict()
        finally:
            self.on_annotation_end(ctx)

    def on_annotation_start(self, ctx: AnnotationContext) -> None:
        if self._test_pass:
            return
        if (self.media_sample or self.media_ids) and not self.preview:
            raise ValueError(
                "SCOUT runs on the whole annotation set (it reads every image's state to pick a "
                "round), so pilots and chosen media items don't apply; a preview shows its latest "
                "detector on a few images"
            )
        self.states: dict[int, str] = {}  # media id -> U, S or L
        self.media: dict[int, dict] = {}
        self.points: dict[int, list[dict]] = {}
        self.test_media: dict[int, dict] = {}
        self.test_points: dict[int, list[dict]] = {}
        self.run_summary: dict = {}

    def on_media_points(self, media_meta: dict, points: list[dict], proposed: list[dict]) -> bool:
        media_id = int(media_meta["id"])
        if self._test_pass:
            self.test_media[media_id] = media_meta
            self.test_points[media_id] = points
            return False
        self.states[media_id] = image_state(points, self.excluded_label_id)
        self.media[media_id] = media_meta
        self.points[media_id] = points
        return False  # images are downloaded after the loop, only if a round runs

    def on_media_loop_end(self, ctx: AnnotationContext) -> None:
        if self._test_pass:
            return
        if self.preview:
            return self._preview(ctx)
        n = Counter(self.states.values())
        counts = f"{n[U]} U, {n[S]} S, {n[L]} L" + (f", {n[X]} X (excluded)" if n[X] else "")
        if n[S] and self.mode == "train":
            return self._report(
                f"{counts}: waiting for {n[S]} S images to be reviewed", waiting=n[S]
            )
        if (self.validation or {}).get("method", "holdout_set") != "holdout_set":
            raise ValueError(f"SCOUT scores rounds on a holdout test set, not {self.validation}")
        registry = self.version_registry(ctx.base_annotation_set_id)
        if isinstance(self.sqapi, DryRunAPI):  # a dry run keeps nothing
            registry = Registry(OverlayStore(registry.store), registry.prefix)
        kept = registry.settings.get("test_set") or []
        chosen = kept_set_ids(registry, "test_set", self.test_choice)
        if len(chosen) > 1:
            raise ValueError(f"SCOUT scores on one test set, not {chosen}")
        self.test_set_id = chosen[0] if chosen else None
        test_note = ""
        if kept and chosen != kept:
            test_note = f"; test set changed from {kept[0]} to {self.test_set_id or 'none'}"
        if self.test_set_id:
            check_can_view(self.sqapi, self.test_set_id, self.run_by)
            self._read_test_set(ctx)
        excluded = set(self.test_media) & set(self.states)  # T images in the base collection
        held = {  # L images with a flagged object annotation: not finished, so not trained on
            i
            for i, s in self.states.items()
            if s == L
            and any(
                a.get("needs_review")
                for p in self.points[i]
                if p.get("x") is not None
                for a in p.get("annotations") or []
            )
        }
        labelled = sorted(i for i, s in self.states.items() if s == L and i not in excluded | held)
        pool = sorted(i for i, s in self.states.items() if s == U and i not in excluded)
        if excluded:
            counts += f" ({len(excluded)} of them in the test set, left out)"
        if not pool:
            return self._report(f"{counts}: every image is labelled")
        if self.mode == "predict":
            return self._predict(ctx, registry, pool, counts)

        host_dir = self.store / urlsplit(self.sqapi.host).netloc
        run_dir = host_dir / str(ctx.base_annotation_set_id)
        if isinstance(self.sqapi, DryRunAPI):  # a dry run trains and selects, but keeps nothing
            # removed when the run's process ends (or the next run replaces it)
            self._dry_dir = tempfile.TemporaryDirectory(prefix="scout-dry-")
            tmp = Path(self._dry_dir.name)
            if run_dir.exists():
                shutil.copytree(run_dir, tmp / "run")
            run_dir = tmp / "run"
        state_file = run_dir / "scout.json"
        state = (
            json.loads(state_file.read_text())
            if state_file.exists()
            else {"classes": [], "rounds": []}
        )
        r = len(state["rounds"])
        selected_file = run_dir / "rounds" / f"r{r:02d}" / "selected.json"
        if selected_file.exists():
            raise RuntimeError(
                f"round {r} was selected but its writes didn't finish: check its images in "
                f"Squidle+, then delete {selected_file} to select again"
            )

        images = self._download([self.media[i] for i in labelled + pool], host_dir)
        # E: before round 0, the images with object annotations (exemplars) give the classes
        exemplars = [] if r else [i for i in pool if self._objects(i)]
        classes = add_classes(
            state["classes"], self._label_names(self.points, labelled if r else exemplars)
        )
        coco, skipped = to_coco(
            [images[i] for i in labelled + pool], {i: self.points[i] for i in labelled}, classes
        )
        test, unscored, test_labels = (
            self._test_coco(host_dir, classes) if self.test_set_id and r else (None, {}, [])
        )
        recipe = self.cfg["detectors"][self.detector]
        cfg = {
            **self.cfg,
            **recipe,
            "model": {**recipe["model"], "weights": self.weights[self.detector]},
            "dataset": {"root": str(host_dir)},
            "output_dir": str(run_dir),
        }
        if not r and cfg["al"]["initial"]["strategy"] == "typiclust":
            features = self._pool_features(pool, images, host_dir, run_dir)
            initial = {**cfg["al"]["initial"], "features": str(features)}
            cfg["al"] = {**cfg["al"], "initial": initial}
        manifest = {"name": f"annotation set {ctx.base_annotation_set_id}", "classes": classes}
        selection = deploy_round(cfg, run_dir, r, coco, manifest, labelled, pool, test)
        chosen = [s["image_id"] for s in selection["selected"]]

        boxes, suggestion_set, used = {}, None, None
        if r:  # round r-1's model predicted the pool; round 0 has no model yet
            preds = run_dir / "rounds" / f"r{r - 1:02d}" / "predictions_pool.json"
            keep = set(chosen)
            records = [rec for rec in json.loads(preds.read_text()) if rec["image_id"] in keep]
            boxes = suggestions(records, self.cfg["suggest"]["threshold"])
        elif exemplars:  # round 0: P conditioned on E
            boxes, used = self._p_suggestions(exemplars, chosen, images, classes, host_dir, run_dir)
        boxes, overlapping = self._new_boxes(boxes, images)
        if boxes:
            suggestion_set = self._suggestion_set(f"round {r}")
        # suggestions first, then the flags
        self._post_suggestions(
            boxes, images, ctx.base_annotation_set_id, suggestion_set, f"round-{r}"
        )
        for media_id in chosen:
            mark_selected(
                self.sqapi, ctx.base_annotation_set_id, media_id, self.assessed_label_id, r
            )
        scores = {}
        if test:
            metrics = json.loads(
                (run_dir / "rounds" / f"r{r - 1:02d}" / "metrics_test.json").read_text()
            )
            scores = {k: metrics[k] for k in ("num_images", "mAP50", "mAP50_95", "P@thr", "R@thr")}
            scores["AP50"] = {c["name"]: metrics[f"AP50/{c['name']}"] for c in classes}
            scores["unscored"] = unscored
            scores["labels"] = len(test_labels)  # the card's evaluation: which labels scored it
            scores["snapshot"] = label_snapshot(test_labels)
        state["classes"] = classes
        set_name = suggestion_set and suggestion_set.get("name")
        state["rounds"].append(
            {
                "round": r,
                "media_ids": chosen,
                "suggestion_set": suggestion_set and suggestion_set["id"],
                "test": scores,
                # for the round's version card (the dashboard's Versions panel)
                "trained_on": {"images": len(labelled), "boxes": len(coco["annotations"])}
                if r
                else None,
                "suggested_boxes": sum(len(b) for b in boxes.values()),
                "suggest_threshold": self.cfg["suggest"]["threshold"]
                if r
                else (self.cfg["p"]["threshold"] if exemplars else None),
                "exemplars": used,  # E as P used it
                "detector": self.detector if r else None,  # the detector this round trained
                "test_set_id": self.test_set_id if scores else None,
            }
        )
        state_file.write_text(json.dumps(state, indent=1))
        kept = None
        if not isinstance(self.sqapi, DryRunAPI):
            weights = run_dir / "rounds" / f"r{r - 1:02d}" / detector.CHECKPOINT if r else None
            kept = save_round(
                self.version_registry(ctx.base_annotation_set_id),
                state["rounds"][-1],
                classes,
                weights,
                dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                self.run_by,
            )
        torch.cuda.empty_cache()

        trained = (
            f"trained on {len(labelled)} L images ({len(coco['annotations'])} boxes), " if r else ""
        )
        n_boxes = sum(len(b) for b in boxes.values())
        left_out = f"; left out {skipped}" if any(skipped.values()) else ""
        left_out += test_note
        if excluded:
            left_out += f"; {len(excluded)} test-set images kept out of L and U"
        if held:
            left_out += (
                f"; {len(held)} L images held out (an annotation on them is flagged for review)"
            )
        if n[X]:
            left_out += f"; {n[X]} excluded images (X) left out"
        if overlapping:
            left_out += (
                f"; {overlapping} suggested boxes left out (they overlap a box with the same label)"
            )
        # scores are comparable only on one test set: show this test set's rounds
        test_rounds = [rd for rd in state["rounds"] if rd.get("test_set_id") == self.test_set_id]
        self._report(
            f"Round {r}: {trained}selected {len(chosen)} of {len(pool)} U images "
            f"({selection['strategy']}), {n_boxes} suggested boxes; flagged for review{left_out}"
            + (f"; {kept}" if kept else "")
            + (f"\n{self._score_table(test_rounds)}" if scores else ""),
            round=r,
            kept_active=kept,
            selected=len(chosen),
            suggestions=n_boxes,
            suggestion_set=set_name,
            excluded=n[X],
            held=len(held),
            **({"test": scores, "test_rounds": test_rounds} if scores else {}),
        )

    def email_annotation_set_user(self, a: dict, counts: dict) -> None:
        """Email the annotation set's owner the run's outcome (in place of the framework's counts):
        when a round was selected, what to review and, with a test set, the scores so far. A dry
        run records it (its subject is in the dry-run summary). A preview sends none."""
        if self.preview:
            return
        dry = isinstance(self.sqapi, DryRunAPI)
        summary = self.run_summary or {}
        outcome = summary.get("outcome", "").partition("\n")[0]
        set_name = html.escape(f"{(a.get('media_collection') or {}).get('name')} / {a.get('name')}")
        url = f"{self.sqapi.host}/geodata/annotation_set/{a.get('id')}"
        if "round" in summary:
            r = summary["round"]
            subject = (
                f"SCOUT (dry run, nothing saved): round {r} would pick {summary['selected']} images"
                if dry
                else f"SCOUT: round {r} is ready for review"
            )
            if summary.get("suggestion_set"):
                boxes = (
                    f", with {summary['suggestions']} suggested boxes in the suggestion set "
                    f'"{html.escape(summary["suggestion_set"])}" (shown as suggestions in '
                    "Annotate and QA/QC)"
                )
                todo = "accept, correct or reject the suggestions, add any missing boxes"
            else:
                boxes = (
                    ". There are no suggested boxes yet: the set had no example boxes to "
                    "suggest from"
                    if not r
                    else ". The detector had no boxes to suggest on them"
                )
                todo = "box every object of the classes you're annotating"
            body = (
                f"SCOUT has picked {summary['selected']} images in "
                f'"<b>{set_name}</b>" and flagged them for review{boxes}.<br><br>\n'
                f"For each flagged image: {todo}, then clear the flag (flags can be cleared in "
                "bulk in the QA/QC screen). Run SCOUT again once no flagged images are left."
                "<br><br>\n"
            )
        elif "predicted" in summary:
            subject = (
                f"SCOUT{' (dry run)' if dry else ''}: {summary['suggestions']} suggested boxes "
                f"from {summary['version']}'s detector"
            )
            where = (
                f' in the suggestion set "{html.escape(summary["suggestion_set"])}"'
                if summary.get("suggestion_set")
                else ""
            )
            body = (
                f"SCOUT ran {summary['version']}'s detector on the {summary['predicted']} "
                f'unlabelled images in "<b>{set_name}</b>" and suggested '
                f"{summary['suggestions']} boxes on {summary['predicted_images']} of them{where}. "
                "No images were picked or flagged. Accept, correct or reject the suggestions in "
                "QA/QC; accepting them doesn't mark an image as reviewed (<i>Image assessed</i>).<br><br>\n"
            )
        elif "waiting" in summary:
            subject = f"SCOUT{' (dry run)' if dry else ''}: no new round, images still flagged"
            body = (
                f'{summary["waiting"]} images in "<b>{set_name}</b>" are still flagged for review, '
                "so SCOUT hasn't picked new ones. Run it again once every flag is cleared."
                "<br><br>\n"
            )
        else:
            subject = f"SCOUT{' (dry run)' if dry else ''}: no new round"
            body = f'"<b>{set_name}</b>": {html.escape(outcome)}.<br><br>\n'
        if summary.get("held"):
            body += (
                f"{summary['held']} reviewed images were left out of training because an "
                "annotation on them is flagged for review; they count again once the flag is "
                "cleared.<br><br>\n"
            )
        if summary.get("excluded"):
            body += (
                f"{summary['excluded']} images are excluded (their whole-image label was changed "
                "to the excluded label) and left out of training and selection.<br><br>\n"
            )
        if summary.get("test_rounds"):
            body += self._score_html(summary["test_rounds"])
        if summary.get("kept_active"):
            body += f"{html.escape(summary['kept_active'])}.<br><br>\n"
        first_name = html.escape(str((a.get("user") or {}).get("first_name") or ""))
        message = (
            f'Hi {first_name},<br><br>\n{body}Open the annotation set: <a href="{url}">{url}</a>'
        )
        self.sqapi.send_user_email(subject, message, user_ids=[(a.get("user") or {}).get("id")])

    def suggestion_set_for(self, parent_data: dict) -> dict:
        """The framework's suggestion set, made before the media loop, is replaced by one per
        round, made when the round's suggestions are written (``_suggestion_set``); the
        media loop reads the base set."""
        self._base_set = parent_data
        return parent_data

    def _suggestion_set(self, title: str) -> dict:
        """A new suggestion set named "<bot name> <title>" (eg: "SCOUT round 3"), by sqapi's own
        call."""
        info = self.annotator_info
        self.annotator_info = {**info, "name": f"{info.get('name') or 'SCOUT'} {title}"}
        try:
            return self.create_supplemental_annotation_set(parent_data=self._base_set)
        finally:
            self.annotator_info = info

    def _new_boxes(self, boxes: dict, images: dict) -> tuple[dict, int]:
        """`boxes` (media id -> suggestion outlines, in pixels) less those that overlap a box or
        polygon already in the base set with the same label (IoU with its bounding box, as the
        detector learns it, at or above the bots' ``iou_threshold``, 0.5), so suggestions don't
        double up what people have drawn. Points without an outline are ignored. Returns the boxes left (only images that have some) and
        how many were left out."""
        kept, left_out = {}, 0
        for media_id, found in boxes.items():
            w, h = images[media_id]["width"], images[media_id]["height"]
            drawn = [
                (
                    {a.get("label_id") for a in p.get("annotations") or []},
                    _shape(
                        [[(p["x"] + dx) * w, (p["y"] + dy) * h] for dx, dy in p["data"]["polygon"]]
                    ).envelope,
                )
                for p in self.points.get(media_id, [])
                if p.get("x") is not None and len((p.get("data") or {}).get("polygon") or []) >= 3
            ]
            new = [
                b
                for b in found
                if not any(
                    b["label_id"] in labels
                    and polygon_iou(_shape(b["polygon"]), shape) >= self.iou_threshold
                    for labels, shape in drawn
                )
            ]
            left_out += len(found) - len(new)
            if new:
                kept[media_id] = new
        return kept, left_out

    def _post_suggestions(
        self, boxes: dict, images: dict, base_id: int, suggestion_set: dict | None, version: str
    ) -> None:
        """Write `boxes` (media id -> suggestion outlines) as new points in the suggestion set
        (in a preview, recorded only: they go to the base set, as the preview draws them). Labels
        are the set's own label ids (no label map) and carry the run's provenance, with `version`
        (the round, eg ``round-3``) as ``data.bot.version``."""
        set_id = suggestion_set["id"] if suggestion_set else base_id
        self.register_identity_label_codes(
            {b["label_id"] for found in boxes.values() for b in found}
        )
        with provenance(self.provenance_model(), version):
            for media_id, found in boxes.items():
                img = images[media_id]
                new_points = [
                    self.create_annotation_label_point_px(
                        b["label_id"],
                        likelihood=round(b["score"], 4),
                        polygon=b["polygon"],
                        width=img["width"],
                        height=img["height"],
                    )
                    for b in found
                ]
                post_new_points(
                    self.sqapi,
                    new_points,
                    media_id=media_id,
                    base_annotation_set_id=base_id,
                    annotation_set_id=set_id,
                    point_annotation_set_id=set_id,
                )

    def _active_boxes(self, registry, ids: list[int], host_dir: Path):
        """The active round's detector (the latest round's, unless another was chosen in the
        Rounds panel) on images `ids`: its version, card, the images and its boxes at or above
        the suggestion threshold; or None if that round has no detector (round 0)."""
        version = registry.active
        weights = version and registry.file_path(version, "weights.pt")
        if not weights:
            return None
        card = registry.card(version)
        images = self._download([self.media[i] for i in ids], host_dir)
        coco = {"images": [images[i] for i in ids], "annotations": []}
        # the round's own detector; rounds from before detectors were recorded were all YOLO26s
        recipe = self.cfg["detectors"][card["round"].get("detector") or "yolo26s"]
        cfg = {**self.cfg, **recipe, "dataset": {"root": str(host_dir)}}
        records = detector.predict(cfg, weights, coco, {"classes": card["classes"]}, ids)
        torch.cuda.empty_cache()
        return version, card, images, suggestions(records, self.cfg["suggest"]["threshold"])

    def _preview(self, ctx: AnnotationContext) -> None:
        """A preview (a dry run on a few sampled images): the active round's detector on them,
        its boxes as suggestions to draw. No training, selection, flags or state change."""
        host_dir = self.store / urlsplit(self.sqapi.host).netloc
        registry = self.version_registry(ctx.base_annotation_set_id)
        ids = sorted(self.media)
        found = self._active_boxes(registry, ids, host_dir)
        if found is None:
            return self._report(
                f"Preview: {registry.active or 'no round yet'} has no detector: SCOUT trains its "
                "first one from round 0's reviewed images, when it picks round 1"
            )
        version, card, images, boxes = found
        self._post_suggestions(boxes, images, ctx.base_annotation_set_id, None, version)
        on = card["round"]["trained_on"]
        n = sum(len(b) for b in boxes.values())
        return self._report(
            f"Preview: {version}'s detector (trained on {on['images']} images, {on['boxes']} "
            f"boxes) on {len(ids)} images: "
            f"{n} boxes at or above {self.cfg['suggest']['threshold']:g}"
        )

    def _predict(self, ctx: AnnotationContext, registry, pool: list[int], counts: str) -> None:
        """Predict only: the active round's detector on every U image (test-set images left
        out), its boxes in a new suggestion set ("SCOUT predictions, round-N"). Nothing is
        trained, picked or flagged, and no round is saved: accepted boxes don't make an image
        L (that still takes SCOUT picking it and a review)."""
        host_dir = self.store / urlsplit(self.sqapi.host).netloc
        found = self._active_boxes(registry, pool, host_dir)
        if found is None:
            return self._report(
                f"{counts}: predict only needs a trained detector; "
                f"{registry.active or 'no round yet'} has none (the first is trained in round 1)"
            )
        version, _, images, boxes = found
        boxes, overlapping = self._new_boxes(boxes, images)
        n = sum(len(b) for b in boxes.values())
        set_name = None
        if boxes:
            suggestion_set = self._suggestion_set(f"predictions, {version}")
            set_name = suggestion_set and suggestion_set.get("name")
            self._post_suggestions(
                boxes, images, ctx.base_annotation_set_id, suggestion_set, version
            )
        return self._report(
            f"Predict only: {version}'s detector on {len(pool)} U images: {n} boxes at or above "
            f"{self.cfg['suggest']['threshold']:g} on {len(boxes)} of them ({counts})"
            + (
                f"; {overlapping} left out (they overlap a box with the same label)"
                if overlapping
                else ""
            ),
            predicted=len(pool),
            predicted_images=len(boxes),
            suggestions=n,
            suggestion_set=set_name,
            version=version,
        )

    def _report(self, outcome: str, **extra) -> None:
        self.log.info(outcome)
        self.run_summary = {"outcome": outcome, **extra}

    def _read_test_set(self, ctx: AnnotationContext) -> None:
        """T's media and points, by a second pass of the media loop over T (the refinable
        classifier's pattern for its seed sets). T's labels are matched by label id, so its
        label scheme must be the base set's or the one the base set's extends."""
        base = self.sqapi.get(f"/api/annotation_set/{ctx.base_annotation_set_id}").execute().json()
        test = self.sqapi.get(f"/api/annotation_set/{self.test_set_id}").execute().json()
        scheme = base.get("label_scheme") or {}
        allowed = {scheme.get("id"), scheme.get("parent_label_scheme_id")} - {None}
        test_scheme = (test.get("label_scheme") or {}).get("id")
        if test_scheme not in allowed:
            raise ValueError(
                f"test set {self.test_set_id}: label scheme {test_scheme} isn't the base set's "
                f"({scheme.get('id')}) or its parent"
            )
        self._test_pass = True
        try:
            self.annotate_media_list(
                {"id": self.test_set_id, "media_collection": test.get("media_collection") or {}}
            )
        finally:
            self._test_pass = False
        if not self.test_media:
            raise ValueError(f"test set {self.test_set_id} has no media")

    def _test_coco(
        self, host_dir: Path, classes: list[dict]
    ) -> tuple[dict, dict[str, int], list[tuple[int, int]]]:
        """T as COCO, every image of T's collection (an image without annotations is empty),
        with annotations of M's classes only; the count per label name of T's annotations left
        out because M has no such class; and the (point id, label id) pairs scored."""
        images = self._download(list(self.test_media.values()), host_dir)
        known = {c["category_id"] for c in classes}
        points, unscored, scored = {}, Counter(), []
        for media_id, pts in self.test_points.items():
            points[media_id] = []
            for p in pts:
                label = ((p.get("annotations") or [{}])[0]).get("label_id")
                if p.get("x") is not None and label is not None and label not in known:
                    unscored[label] += 1
                else:
                    points[media_id].append(p)
                    if p.get("x") is not None and label is not None:
                        scored.append((p["id"], label))
        coco, skipped = to_coco([images[i] for i in sorted(images)], points, classes)
        if any(skipped.values()):
            self.log.warning("Test set: annotations left out of scoring: %s", skipped)
        names = self._label_names(self.test_points, list(self.test_points), set(unscored))
        return coco, {names[i]: n for i, n in unscored.items()}, scored

    @staticmethod
    def _score_table(rounds: list[dict]) -> str:
        """Scores on T of the model behind each round so far (round 0 has none)."""
        rows = [
            "Test set scores of the model that selected each round (P, R at the suggestion threshold):",
            "round  images  mAP50  mAP50-95  P     R     AP50 per class",
        ]
        for rd in rounds:
            t = rd.get("test")
            if t:
                per_class = ", ".join(f"{k} {v:.3f}" for k, v in t["AP50"].items())
                rows.append(
                    f"{rd['round']:>5}  {t['num_images']:>6}  {t['mAP50']:.3f}  "
                    f"{t['mAP50_95']:.3f}     {t['P@thr']:.2f}  {t['R@thr']:.2f}  {per_class}"
                )
        if rounds[-1]["test"].get("unscored"):
            rows.append(f"Not scored (no such class in M yet): {rounds[-1]['test']['unscored']}")
        return "\n".join(rows)

    @staticmethod
    def _score_html(rounds: list[dict]) -> str:
        """`_score_table` for the email: one labelled line per round (Squidle+'s email keeps line
        breaks and bold but drops tables and preformatted text)."""
        lines = []
        for rd in rounds:
            t = rd.get("test")
            if t:
                per_class = ", ".join(f"{html.escape(k)} {v:.3f}" for k, v in t["AP50"].items())
                lines.append(
                    f"Round {rd['round']}: mAP50 <b>{t['mAP50']:.3f}</b>, mAP50-95 "
                    f"{t['mAP50_95']:.3f}, precision {t['P@thr']:.2f}, recall {t['R@thr']:.2f}; "
                    f"AP50 {per_class}"
                )
        test = rounds[-1]["test"]
        out = (
            f"<b>Test set scores</b> ({test['num_images']} images) of the model that selected "
            "each round (precision and recall at the suggestion threshold):<br>\n"
            + "<br>\n".join(lines)
        )
        if unscored := test.get("unscored"):
            names = ", ".join(f"{html.escape(k)} ({n})" for k, n in unscored.items())
            out += f"<br>\nNot scored (no such class in the detector yet): {names}"
        return out + "<br><br>\n"

    def _download(self, media: list[dict], host_dir: Path) -> dict[int, dict]:
        """The images as COCO image records (id = media id), downloaded into host_dir/images
        (where odal's detector reads them) unless already there."""
        result = self.sqapi.download_media(
            media,
            host_dir / "images",
            filename="{id}{ext}",
            metadata=None,
        )
        if result.failed:
            raise RuntimeError(
                f"{len(result.failed)} images failed to download: {result.failed[:3]}"
            )
        images = {}
        for path in result.downloaded + result.skipped:
            media_id = int(path.stem)
            with Image.open(path) as im:
                width, height = im.size
            images[media_id] = {
                "id": media_id,
                "file_name": path.name,
                "width": width,
                "height": height,
            }
        return images

    def _objects(self, media_id: int) -> list[dict]:
        """An image's object annotations (points with an outline position)."""
        return [p for p in self.points[media_id] if p.get("x") is not None]

    def _pool_features(
        self, pool: list[int], images: dict[int, dict], host_dir: Path, run_dir: Path
    ) -> Path:
        """Round 0's TypiClust features: DINOv2 embeddings of the pool's images, as odal-features
        makes them (D51), in a feature cache under round0/features (outside rounds/: round 1
        trains in rounds/r00 and clears it first)."""
        from odal.features import MODEL, SIZE, embed, load_model

        out = run_dir / "round0" / "features"
        out.mkdir(parents=True, exist_ok=True)
        model, weights = load_model()
        feats = embed(model, [host_dir / "images" / images[i]["file_name"] for i in pool])
        del model
        torch.cuda.empty_cache()
        np.save(out / "features.npy", feats)
        (out / "image_ids.json").write_text(json.dumps(pool))
        provenance = {"model": MODEL, "input_hw": SIZE, "n_images": len(pool)}
        provenance["weights_sha256"] = sha256(weights)
        (out / "provenance.json").write_text(json.dumps(provenance, indent=1))
        return out

    def _p_suggestions(
        self,
        exemplars: list[int],
        chosen: list[int],
        images: dict[int, dict],
        classes: list[dict],
        host_dir: Path,
        run_dir: Path,
    ) -> tuple[dict[int, list[dict]], dict[str, int]]:
        """Round 0's suggestions: P (SAM3-FSOD, ``odal.fewshot``, the config's ``p``) conditioned on
        E (the exemplars' object annotations) on the chosen images, its boxes at or above
        ``p.threshold``; and E as used (images and boxes, without those left out). Its package
        and predictions are kept in round0/p."""
        from odal.fewshot import run_sam3fsod  # extra fsod

        det = self.cfg["p"]["detector"]
        det["method"]["sam3"]["checkpoint_path"] = self.weights["segmenter"]
        support, skipped = to_coco(
            [images[i] for i in exemplars], {i: self.points[i] for i in exemplars}, classes
        )
        if any(skipped.values()):
            self.log.warning("Exemplars left out of E: %s", skipped)
        query = {"images": [images[i] for i in chosen], "annotations": []}
        query["categories"] = support["categories"]
        pkg = run_dir / "round0" / "p"
        pkg.mkdir(parents=True, exist_ok=True)
        (pkg / "support.json").write_text(json.dumps(support))
        (pkg / "test_gt.json").write_text(json.dumps(query))
        records = run_sam3fsod(det, pkg, host_dir / "images")
        torch.cuda.empty_cache()
        (pkg / "predictions.json").write_text(json.dumps(records))
        used = {
            "images": len({a["image_id"] for a in support["annotations"]}),
            "boxes": len(support["annotations"]),
        }
        return suggestions(records, self.cfg["p"]["threshold"]), used

    def _label_names(
        self, points: dict[int, list[dict]], media_ids: list[int], only: set[int] | None = None
    ) -> dict[int, str]:
        """Names of the labels on these images' object annotations (label id -> name),
        restricted to `only` when given."""
        ids = {
            a["label_id"]
            for i in media_ids
            for p in points[i]
            if p.get("x") is not None
            for a in p.get("annotations") or []
            if a.get("label_id") is not None and (only is None or a["label_id"] in only)
        }
        return {i: self.sqapi.get(f"/api/label/{i}").execute().json()["name"] for i in ids}
