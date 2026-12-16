"""Simulated pool-based active learning for detector M (docs/AL_Engine_Plan.md).

Round r: the acquisition strategy picks S_r from the unlabelled pool U (round 0 picks L0, with
no model yet), the simulated oracle reveals their complete ground truth, M is retrained from its
pretrained weights on L_r for the configured fixed schedule, evaluated on val, and run on the
remaining pool for the next round. Rounds continue until the label budget or the pool is used up.
Ablation (D42): al.warm_start continues each round from the previous round's model instead, and
al.checkpoint=best keeps the val-selected epoch (early stopping via train.patience), and
al.lr0_from_round = {round: n, lr0: x} trains rounds r >= n with peak learning rate x instead of
train.lr0 (warmup and the rest of the schedule unchanged; D44).

A round is built from steps the Squidle+ bot reuses in deployment order (docs/Squidle_Plan.md,
phase C): `draw` selects from the pool, `round_config` + `train_m` train M on the labelled
images, `predict_pool` runs M on the unlabelled ones for the next selection. Only `run_round`
adds the simulation: the oracle that reveals ground truth, val evaluation, cost and logging.

Each rounds/rNN/ directory is laid out like a supervised run directory (config_resolved.yaml,
train/weights/last.pt, predictions_val.json, metrics_val.json, timing.json), so
`odal-evaluate --run-dir <round> --split test` scores its checkpoint once the run is finished.
timing.json is written last and marks a round complete. Test ids are never used here.
"""

import csv
import glob
import hashlib
import json
import secrets
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml

from odal import detector
from odal.acquisition import STRATEGIES, select
from odal.cli import config_parser, init_wandb, load_config, write_invocation
from odal.datasets import load_export
from odal.evaluate import coco_metrics, predict_and_evaluate


def ids_sha256(ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest()


def budget(oracle: dict[int, list], labelled: list[int], names: dict[int, str]) -> dict:
    """Annotation cost of the revealed set: images, boxes (per class) and verified-empty images."""
    anns = [a for i in labelled for a in oracle[i]]
    per_class = Counter(names[a["category_id"]] for a in anns)
    return {
        "images": len(labelled),
        "boxes": len(anns),
        "boxes_per_class": {n: per_class[n] for n in names.values()},
        "empty_images": sum(not oracle[i] for i in labelled),
    }


def clear_incomplete(rdir: Path) -> None:
    """Delete everything an interrupted round wrote except its persisted selection."""
    for child in rdir.iterdir():
        if child.name == "selected.json":
            continue
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink()


def p_cache(pattern: str | None, seed: int) -> Path | None:
    """A P cache from a glob with {seed} filled in (cache keys differ by seed, so one config
    serves all seeds), which must match exactly one complete entry (D49); None without one."""
    if not pattern:
        return None
    pattern = pattern.format(seed=seed)
    found = [Path(p) for p in sorted(glob.glob(pattern)) if Path(p, "provenance.json").exists()]
    if len(found) != 1:
        raise SystemExit(f"P cache {pattern}: {len(found)} complete caches match, need one")
    return found[0]


def draw(cfg: dict, r: int, pool: list[int], remaining: int, prev: Path | None) -> dict:
    """Round r's selection record from `pool` (sorted unlabelled ids), at most `remaining`
    images; `prev` holds the previous round's pool predictions (None at round 0)."""
    al = cfg["al"]
    phase = al["initial"] if r == 0 else al["acquisition"]
    k = min(phase["size"], remaining)
    # One independent stream per round, fixed by (seed, round) alone: L0 is identical across
    # arms that share the seed and round-0 settings, whatever their later strategy.
    rng = np.random.default_rng(np.random.SeedSequence(al["seed"], spawn_key=(r,)))
    params = {key: v for key, v in phase.items() if key not in ("strategy", "size")}
    p_dir = p_cache(
        al.get("p_cache"), al["seed"]
    )  # D47: P's static predictions, checked against L0 in main()
    p_preds = p_dir / "predictions.json" if p_dir else None
    ctx = {"round": r, "pool_predictions": prev, "p_predictions": p_preds, "params": params}
    return {
        "round": r,
        "strategy": phase["strategy"],
        "k": k,
        "pool_size": len(pool),
        "selected": select(phase["strategy"], pool, k, rng, ctx),
    }


def round_config(cfg: dict, rdir: Path, r: int) -> dict:
    """Round r's training config: the run's config with output_dir = rdir, and the D42/D44
    ablation settings applied (warm start from round r-1's model, lower peak LR from a round)."""
    al = cfg["al"]
    weights = cfg["model"]["weights"]
    if al.get("warm_start") and r:  # D42: continue from the previous round's model
        weights = str(rdir.parent / f"r{r - 1:02d}" / detector.CHECKPOINT)
    train = {**cfg["train"], "seed": al["seed"]}
    later = al.get("lr0_from_round")
    if later and r >= later["round"]:  # D44: lower peak LR once the model is fitted to UDD
        train["lr0"] = later["lr0"]
    return {
        **cfg,
        "output_dir": str(rdir),
        "model": {**cfg["model"], "weights": weights},
        "train": train,
    }


def train_m(
    round_cfg: dict,
    rdir: Path,
    coco: dict,
    manifest: dict,
    train_ids: list[int],
    val_ids: list[int],
) -> dict:
    """Train M on train_ids (val_ids for per-epoch val only) and leave the round's model at
    rdir / detector.CHECKPOINT; `coco` holds the annotations M may see. Returns timing fields:
    train_seconds and, with al.checkpoint = best, the epochs trained and the epoch kept."""
    t0 = time.perf_counter()
    detector.fit(round_cfg, rdir, coco, manifest, {"train": train_ids, "val": val_ids}, False)
    timing = {"train_seconds": time.perf_counter() - t0}
    checkpoint = rdir / detector.CHECKPOINT
    best = checkpoint.with_name("best.pt")
    if round_cfg["al"].get("checkpoint", "last") == "best":
        # Early stopping (D42): the round's model is Ultralytics' val-selected best.pt (fitness =
        # val mAP50-95), moved over last.pt so evaluation, pool prediction and warm start read it.
        with (checkpoint.parents[1] / "results.csv").open() as f:
            val_map = [float(row["metrics/mAP50-95(B)"]) for row in csv.DictReader(f)]
        timing["epochs_trained"] = len(val_map)
        timing["selected_epoch"] = val_map.index(max(val_map)) + 1
        best.replace(checkpoint)
    else:
        # Fixed schedule (D5): the final checkpoint is the model; best.pt is val-selected.
        best.unlink(missing_ok=True)
    return timing


def predict_pool(round_cfg: dict, rdir: Path, coco: dict, manifest: dict, ids: list[int]) -> float:
    """Run the round's model on the unlabelled images `ids` and write rdir/predictions_pool.json,
    which the next round's strategy reads; returns the seconds taken (0 for an empty pool)."""
    if not ids:
        return 0.0
    t0 = time.perf_counter()
    records = detector.predict(round_cfg, rdir / detector.CHECKPOINT, coco, manifest, ids)
    (rdir / "predictions_pool.json").write_text(json.dumps(records))
    return time.perf_counter() - t0


def deploy_round(
    cfg: dict,
    run_dir: Path,
    r: int,
    coco: dict,
    manifest: dict,
    labelled: list[int],
    pool: list[int],
    test: dict | None = None,
) -> dict:
    """SCOUT's round r on a live annotation set (docs/Squidle_Plan.md, phase D): no oracle, no
    val set. `labelled` is every reviewed image (L), `pool` the unlabelled ones (U), both sorted;
    `coco` holds L's annotations.

    For r >= 1, round r-1's images have just been reviewed: train M on L and predict the pool in
    round r-1's directory, as the simulation's round r-1 does, then draw round r. Round 0 only
    draws. A SCOUT run directory therefore has a simulation run's layout. Returns round r's
    selection, also written to rounds/rNN/selected.json.

    `test` (optional, a reference test set T): a COCO dict of T's images and their annotations
    of M's classes only, kept apart from `coco` so training never sees it. For r >= 1 the new
    model is scored on all of T's images (predictions_test.json, metrics_test.json in round
    r-1's directory), with precision and recall at the config's suggestion threshold."""
    if cfg["al"].get("checkpoint", "last") == "best":
        raise ValueError("al.checkpoint: best needs a val set; deployment has none")
    rdir = run_dir / "rounds" / f"r{r:02d}"
    if (rdir / "selected.json").exists():
        raise FileExistsError(f"{rdir}: round {r} is already selected")
    prev = None
    if r:
        pdir = rdir.with_name(f"r{r - 1:02d}")
        clear_incomplete(pdir)  # a failed earlier attempt; round r-1's selection is kept
        (pdir / "labelled_ids.json").write_text(
            json.dumps({"sha256": ids_sha256(labelled), "ids": labelled})
        )
        round_cfg = round_config(cfg, pdir, r - 1)
        (pdir / "config_resolved.yaml").write_text(yaml.safe_dump(round_cfg, sort_keys=False))
        # Ultralytics validates the final epoch whatever train.val says, so it needs a val list:
        # L stands in (the weights don't depend on it).
        timing = train_m(round_cfg, pdir, coco, manifest, labelled, labelled)
        timing["pool_predict_seconds"] = predict_pool(round_cfg, pdir, coco, manifest, pool)
        if test:
            t0 = time.perf_counter()
            ids = [i["id"] for i in test["images"]]
            records = detector.predict(round_cfg, pdir / detector.CHECKPOINT, test, manifest, ids)
            metrics = {"split": "test", "num_images": len(ids)}
            metrics |= coco_metrics(test, records, ids, cfg["suggest"]["threshold"])
            (pdir / "predictions_test.json").write_text(json.dumps(records))
            (pdir / "metrics_test.json").write_text(json.dumps(metrics, indent=2))
            timing["test_predict_seconds"] = time.perf_counter() - t0
        (pdir / "timing.json").write_text(json.dumps(timing, indent=2))
        prev = pdir / "predictions_pool.json"
    rdir.mkdir(parents=True, exist_ok=True)
    selection = draw(cfg, r, pool, len(pool), prev)
    (rdir / "selected.json").write_text(json.dumps(selection, indent=1))
    return selection


def run_round(
    cfg: dict,
    rdir: Path,
    r: int,
    labelled: list[int],
    coco: dict,
    manifest: dict,
    oracle: dict[int, list],
    budget_images: int,
) -> list[int]:
    """Select, reveal, train, evaluate and predict the pool for round r; return L_r."""
    val_ids = manifest["splits"]["val"]
    pool = sorted(set(oracle) - set(labelled))
    sel_path = rdir / "selected.json"
    if rdir.exists():
        clear_incomplete(rdir)
    rdir.mkdir(parents=True, exist_ok=True)
    if sel_path.exists():  # interrupted round: reuse its selection, never redraw
        selection = json.loads(sel_path.read_text())
    else:
        prev = rdir.parent / f"r{r - 1:02d}" / "predictions_pool.json"
        selection = draw(cfg, r, pool, budget_images - len(labelled), prev if r else None)
        sel_path.write_text(json.dumps(selection, indent=1))

    # Simulated oracle: reveal complete ground truth for the selected images ([] = verified empty).
    labelled = sorted(set(labelled) | {s["image_id"] for s in selection["selected"]})
    (rdir / "labelled_ids.json").write_text(
        json.dumps({"sha256": ids_sha256(labelled), "ids": labelled})
    )
    val = set(val_ids)
    visible = {
        **coco,
        "annotations": [a for i in labelled for a in oracle[i]]
        + [a for a in coco["annotations"] if a["image_id"] in val],
    }
    round_cfg = round_config(cfg, rdir, r)
    (rdir / "config_resolved.yaml").write_text(yaml.safe_dump(round_cfg, sort_keys=False))
    trained = train_m(round_cfg, rdir, visible, manifest, labelled, val_ids)
    metrics = predict_and_evaluate(rdir, "val")
    remaining = sorted(set(oracle) - set(labelled))
    pool_seconds = predict_pool(round_cfg, rdir, visible, manifest, remaining)

    cost = budget(oracle, labelled, {c["id"]: c["name"] for c in coco["categories"]})
    (rdir / "budget.json").write_text(json.dumps(cost, indent=1))
    timing = {
        "train_seconds": trained.pop("train_seconds"),
        "val_predict_seconds": metrics["predict_seconds"],
        "pool_predict_seconds": pool_seconds,
        **trained,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
    }
    import wandb  # simulation logging only: the Squidle+ bot imports this module without it

    wandb.log(
        {
            "round": r,
            "labelled_images": cost["images"],
            "labelled_boxes": cost["boxes"],
            **{f"val/{k}": v for k, v in metrics.items() if isinstance(v, float)},
            **timing,
        },
        step=r,
    )
    (rdir / "timing.json").write_text(json.dumps(timing, indent=2))
    print(
        f"round {r:2d}: {cost['images']} images, {cost['boxes']} boxes, "
        f"val mAP50-95 {metrics['mAP50_95']:.3f}, train {timing['train_seconds'] / 60:.1f} min"
    )
    return labelled


def check_config(cfg: dict) -> None:
    """Reject settings odal-al cannot run, before any directory is created."""
    al = cfg["al"]
    for phase in ("initial", "acquisition"):
        if al[phase]["strategy"] not in STRATEGIES:
            raise SystemExit(f"al.{phase}.strategy must be one of {sorted(STRATEGIES)}")
    if al.get("checkpoint", "last") not in ("last", "best"):
        raise SystemExit("al.checkpoint must be last or best")
    if al.get("checkpoint") == "best" and not cfg["train"].get("val"):
        raise SystemExit("al.checkpoint=best needs train.val=true (per-epoch val selects it)")
    later = al.get("lr0_from_round")
    if later and (set(later) != {"round", "lr0"} or later["round"] < 1):
        raise SystemExit("al.lr0_from_round must be {round: n >= 1, lr0: x}")
    if al.get("warm_start") and cfg["model"]["arch"] == "fasterrcnn":
        raise SystemExit("al.warm_start is implemented for Ultralytics detectors only")
    if "seed" in cfg["train"]:
        raise SystemExit("Set al.seed, not train.seed: one seed drives selection and training")
    acq = al["acquisition"]
    blocks = [acq, acq.get("p", {}), acq.get("m", {})] if acq["strategy"] == "split" else [acq]
    if any(b.get("strategy") == "unmatched_p" and "then" not in b for b in blocks):
        raise SystemExit("unmatched_p needs a then: {strategy: ...} block for a short round")
    if acq["strategy"] == "split" and (
        min(acq["p_share"]) > 1 or not all(0 <= v <= 1 for v in acq["p_share"].values())
    ):
        raise SystemExit("al.acquisition.p_share: first round <= 1, shares in [0, 1]")
    if cfg["dataset"]["pool_split"] in ("val", "test"):
        raise SystemExit("dataset.pool_split must be a training split")


def main() -> None:
    p = config_parser("Simulated active learning: acquire, reveal, retrain M, evaluate on val")
    p.add_argument(
        "--resume",
        action="store_true",
        help="continue an existing run from its first incomplete round (config must match)",
    )
    args = p.parse_args()
    cfg = load_config(args.config, args.overrides)
    check_config(cfg)
    al = cfg["al"]

    run_dir = Path(cfg["output_dir"])
    resolved = run_dir / "config_resolved.yaml"
    if args.resume:
        if not resolved.exists():
            raise SystemExit(f"--resume: no run at {run_dir}")
        if yaml.safe_load(resolved.read_text()) != cfg:
            raise SystemExit(f"--resume: config differs from {resolved}; use a new output_dir")
        write_invocation(
            run_dir, args, f"run_invocation_resume_{time.strftime('%Y%m%d-%H%M%S')}.json"
        )
    else:
        if run_dir.exists():
            raise SystemExit(f"{run_dir} exists; pass --resume to continue it")
        run_dir.mkdir(parents=True)
        resolved.write_text(yaml.safe_dump(cfg, sort_keys=False))
        write_invocation(run_dir, args)

    coco, manifest = load_export(Path(cfg["dataset"]["root"]))
    pool_ids = manifest["splits"][cfg["dataset"]["pool_split"]]
    oracle: dict[int, list] = {i: [] for i in pool_ids}  # full pool GT; read only for revealed ids
    for a in coco["annotations"]:
        if a["image_id"] in oracle:
            oracle[a["image_id"]].append(a)
    budget_images = min(al["budget_images"] or len(pool_ids), len(pool_ids))
    if p_dir := p_cache(
        al.get("p_cache"), al["seed"]
    ):  # P's E must come from this run's L0, so E reveals no extra labels
        l0 = [
            s["image_id"] for s in draw(cfg, 0, sorted(pool_ids), budget_images, None)["selected"]
        ]
        p_l0 = json.loads((p_dir / "provenance.json").read_text())["l0_sha256"]
        if p_l0 != ids_sha256(sorted(l0)):
            raise SystemExit(f"al.p_cache {p_dir}: its support set E is not from this run's L0")

    id_file = run_dir / "wandb_run_id.txt"
    if not id_file.exists():
        id_file.write_text(secrets.token_hex(8))  # W&B run ids: lowercase alphanumeric
    init_wandb(cfg, run_dir, id=id_file.read_text(), resume="allow")
    labelled: list[int] = []
    r = 0
    while len(labelled) < budget_images:
        rdir = run_dir / "rounds" / f"r{r:02d}"
        if (rdir / "timing.json").exists():
            labelled = json.loads((rdir / "labelled_ids.json").read_text())["ids"]
        else:
            labelled = run_round(cfg, rdir, r, labelled, coco, manifest, oracle, budget_images)
        r += 1
    import wandb

    wandb.finish()
    print(f"done: {r} rounds, {len(labelled)} of {len(pool_ids)} pool images labelled")


if __name__ == "__main__":
    main()
