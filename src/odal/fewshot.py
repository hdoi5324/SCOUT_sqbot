"""Few-shot detector P (docs/P_Integration_Plan.md): support sets E, and static P runs.

`odal-support -c <al config> [--set al.seed=S] --k K` recomputes the run's L0 exactly as round 0
of `odal-al` draws it and samples up to K annotations per category from L0 (all of a category's
L0 annotations if it has fewer), as SAM3-FSOD's `sample_k_shot_support` does: per category in
ascending id order, shuffle with `random.Random(seed)` and take the first K. K counts
annotations, not images; other objects in a support image are not part of E. E lies inside L0,
so it reveals no labels beyond round 0.

Writes `<dataset.root>/support/seed<S>_k<K>/` (committed to git; D45):

    support.json     COCO: the support images, all categories, the selected annotations only
                     (boxes and polygons, as in the export)
    provenance.json  seed, k, per-category counts taken and available, selected annotation ids,
                     L0 ids and sha256, SHA-256 of support.json
    run_invocation.json

`odal-p -c configs/p/<detector>.yaml [--set support.seed=S]` runs P once, conditioned on E, on
the seed's U0 (pool split minus L0) plus val, and caches the result (step 4, D47):

    <cache_root>/<detector>/seed<S>_k<K>_<key>/
      package/          episode package both detectors read: support.json (E), test_gt.json
                        (query images; annotations of val images only, for the detectors' own
                        eval, never pool labels), provenance.json
      predictions.json  records image_id, category_id, bbox [x, y, w, h] absolute px, score,
                        plus the detector's raw score parts (SAM3-FSOD: sam3_score, dino_*)
      metrics_val.json  odal.evaluate.coco_metrics on val, and the same class-agnostic
      provenance.json   written last: marks the entry complete
      config_resolved.yaml, run_invocation.json

The key hashes the detector settings and code version, E's SHA-256, the query image ids and
the export's provenance.json, so a changed input gets a new entry; a complete entry is reused.
SAM3-FSOD runs in process (extra `fsod`, D46); FSOD-VFM runs out of process in its own
environment via its `scripts/run_episodic_coco_package.py`.
"""

import hashlib
import importlib.metadata
import json
import os
import random
import shutil
import subprocess
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import yaml

from odal.al import draw, ids_sha256
from odal.cli import config_parser, git_state, load_config, write_invocation
from odal.datasets import load_export, sha256
from odal.evaluate import coco_metrics


def l0_ids(cfg: dict, manifest: dict) -> list[int]:
    """The run's L0: round 0 of odal-al with the same config and seed."""
    pool = sorted(manifest["splits"][cfg["dataset"]["pool_split"]])
    budget = min(cfg["al"]["budget_images"] or len(pool), len(pool))
    return sorted(s["image_id"] for s in draw(cfg, 0, pool, budget, None)["selected"])


def sample_support(coco: dict, image_ids: list[int], k: int, seed: int) -> dict:
    """Up to k annotations per category from `image_ids`, in SAM3-FSOD's sampling order."""
    ids = set(image_ids)
    by_cat = defaultdict(list)
    for a in coco["annotations"]:  # export order, as the support pool SAM3-FSOD would read
        if a["image_id"] in ids:
            by_cat[a["category_id"]].append(a)
    rng = random.Random(seed)
    selected = []
    for cat in sorted(by_cat):
        anns = list(by_cat[cat])
        rng.shuffle(anns)
        selected += anns[:k]
    chosen = {a["image_id"] for a in selected}
    return {
        "images": [img for img in coco["images"] if img["id"] in chosen],
        "categories": coco["categories"],
        "annotations": selected,
    }


def main() -> None:
    p = config_parser("Sample a k-shot support set E for P from an AL run's L0")
    p.add_argument("--k", type=int, required=True, help="annotations per category")
    p.add_argument("--check-run", type=Path, help="AL run dir whose r00 L0 must match")
    args = p.parse_args()
    if args.k < 1:
        raise SystemExit("--k must be >= 1")
    cfg = load_config(args.config, args.overrides)
    seed = cfg["al"]["seed"]
    root = Path(cfg["dataset"]["root"])
    coco, manifest = load_export(root)
    l0 = l0_ids(cfg, manifest)
    if args.check_run:
        run_l0 = json.loads((args.check_run / "rounds/r00/labelled_ids.json").read_text())
        if run_l0["sha256"] != ids_sha256(l0):
            raise SystemExit(f"L0 differs from {args.check_run}: check the config and seed")

    out = root / "support" / f"seed{seed}_k{args.k}"
    if out.exists():
        raise SystemExit(f"{out} exists; E is immutable once used (delete it by hand if unused)")
    support = sample_support(coco, l0, args.k, seed)
    names = {c["id"]: c["name"] for c in coco["categories"]}
    in_l0 = set(l0)
    available = defaultdict(int)
    for a in coco["annotations"]:
        if a["image_id"] in in_l0:
            available[names[a["category_id"]]] += 1
    taken = defaultdict(int)
    for a in support["annotations"]:
        taken[names[a["category_id"]]] += 1

    out.mkdir(parents=True)
    (out / "support.json").write_text(json.dumps(support))
    provenance = {
        "method": "k annotations per category from L0, SAM3-FSOD sample_k_shot_support order",
        "seed": seed,
        "k": args.k,
        "taken_per_category": {n: taken[n] for n in names.values()},
        "available_in_l0": {n: available[n] for n in names.values()},
        "support_images": len(support["images"]),
        "selected_ann_ids": [a["id"] for a in support["annotations"]],
        "l0": {"sha256": ids_sha256(l0), "ids": l0, "initial": cfg["al"]["initial"]},
        "dataset_root": str(root),
        "support_sha256": sha256(out / "support.json"),
    }
    (out / "provenance.json").write_text(json.dumps(provenance, indent=1))
    write_invocation(out, args)
    print(json.dumps({k: provenance[k] for k in ("taken_per_category", "support_images")}))


def episode(coco: dict, manifest: dict, l0: list[int], pool_split: str) -> dict:
    """P's query set: U0 (pool minus L0) plus val. Only val annotations are included."""
    val = set(manifest["splits"]["val"])
    query = (set(manifest["splits"][pool_split]) - set(l0)) | val
    return {
        "images": [i for i in coco["images"] if i["id"] in query],
        "categories": coco["categories"],
        "annotations": [a for a in coco["annotations"] if a["image_id"] in val],
    }


def run_sam3fsod(det: dict, pkg: Path, images: Path) -> list[dict]:
    from fsod_eval.infer_episode import run_multiclass_episode_inference
    from fsod_eval.sample_support import split_support_coco_by_category

    dino, merge = det["method"]["dino"], det["merge"]
    with tempfile.TemporaryDirectory() as tmp:  # its output also holds polygons: not kept
        preds, _ = run_multiclass_episode_inference(
            class_support_cocos=split_support_coco_by_category(
                json.loads((pkg / "support.json").read_text())
            ),
            test_gt=json.loads((pkg / "test_gt.json").read_text()),
            method_config=det["method"],
            images_dir=images,
            output_predictions_path=Path(tmp) / "predictions.json",
            support_geometry=det["support_geometry"],
            merge_method=merge["method"],
            merge_nms_iou=merge["nms_iou"],
            merge_class_agnostic=merge["class_agnostic"],
            merge_top_k=merge["top_k"],
            dino_enable=dino["enabled"],
            dino_score_alpha=dino["score_alpha"],
            dinov2_name=dino["model"],
            dino_long_side=dino["long_side"],
        )
    return preds["annotations"]


def run_fsodvfm(det: dict, pkg: Path, images: Path) -> list[dict]:
    repo = Path(det["repo"]).resolve()
    # The env's interpreter by path: `conda run -n <env> python` finds this repo's .venv python
    # first when it is on PATH (as under uv run).
    envs = json.loads(
        subprocess.run(["conda", "env", "list", "--json"], capture_output=True, check=True).stdout
    )["envs"]
    prefix = [e for e in envs if Path(e).name == det["conda_env"]]
    if len(prefix) != 1:
        raise SystemExit(f"conda env {det['conda_env']!r}: found {prefix}")
    # The runner sets CUDA_VISIBLE_DEVICES for main.py from --devices: pass ours through.
    cmd = [f"{prefix[0]}/bin/python", str(repo / "scripts/run_episodic_coco_package.py")]
    # Absolute paths: the runner's cwd is the FSOD-VFM checkout.
    cmd += ["--package-dir", str(pkg.resolve()), "--images-dir", str(images.resolve())]
    cmd += ["--allow-k-mismatch"]
    cmd += ["--devices", os.environ.get("CUDA_VISIBLE_DEVICES", "0")]
    for k, v in det["args"].items():
        cmd += [f"--{k.replace('_', '-')}", str(v)]
    subprocess.run(cmd, cwd=repo, check=True)
    return json.loads((pkg / "fsodvfm_work/predictions.json").read_text())


RUNNERS = {"sam3fsod": run_sam3fsod, "fsodvfm": run_fsodvfm}


def detector_version(det: dict) -> dict:
    if det["name"] == "sam3fsod":
        url = json.loads(importlib.metadata.distribution("sam3-fsod").read_text("direct_url.json"))
        return {"sam3-fsod": url["vcs_info"]["commit_id"]}

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", det["repo"], *args], capture_output=True, text=True, check=True
        ).stdout.strip()

    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def p_main() -> None:
    p = config_parser("Run few-shot detector P once on a seed's U0 + val and cache it")
    p.add_argument("--force", action="store_true", help="delete an incomplete cache entry")
    args = p.parse_args()
    cfg = load_config(args.config, args.overrides)
    det, data = cfg["detector"], cfg["dataset"]
    if det["name"] not in RUNNERS:
        raise SystemExit(f"detector.name must be one of {sorted(RUNNERS)}")
    root = Path(data["root"])
    images = Path(data["images_dir"] or root / "images").resolve()
    coco, manifest = load_export(root)
    e_dir = root / "support" / f"seed{cfg['support']['seed']}_k{cfg['support']['k']}"
    e_prov = json.loads((e_dir / "provenance.json").read_text())
    if sha256(e_dir / "support.json") != e_prov["support_sha256"]:
        raise SystemExit(f"{e_dir}/support.json does not match its provenance.json")
    test_gt = episode(coco, manifest, e_prov["l0"]["ids"], data["pool_split"])
    val = sorted(manifest["splits"]["val"])
    query = sorted(i["id"] for i in test_gt["images"])

    key_src = {
        "detector": det,
        "version": detector_version(det),
        "support_sha256": e_prov["support_sha256"],
        "query_sha256": ids_sha256(query),
        "dataset_provenance_sha256": sha256(root / "provenance.json"),
    }
    key = hashlib.sha256(json.dumps(key_src, sort_keys=True).encode()).hexdigest()[:12]
    out = Path(cfg["cache_root"]) / det["name"] / f"{e_dir.name}_{key}"
    if (out / "provenance.json").exists():
        print(f"cached: {out}")
        return
    if out.exists():
        if not args.force:
            raise SystemExit(f"{out} is incomplete (no provenance.json); pass --force to redo it")
        shutil.rmtree(out)

    pkg = out / "package"
    pkg.mkdir(parents=True)
    shutil.copyfile(e_dir / "support.json", pkg / "support.json")  # the share refuses chmod
    (pkg / "test_gt.json").write_text(json.dumps(test_gt))
    (pkg / "provenance.json").write_text(
        json.dumps(
            {
                "seed": e_prov["seed"],
                "k_shot": e_prov["k"],
                "allow_k_mismatch": True,  # classes with fewer than k annotations in L0
                "categories": coco["categories"],
                "images_dir": str(images),
                "files": {"support": "support.json", "test_gt": "test_gt.json"},
                "n_test_images": len(query),
            },
            indent=1,
        )
    )
    (out / "config_resolved.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    write_invocation(out, args)

    t0 = time.perf_counter()
    raw = RUNNERS[det["name"]](det, pkg, images)
    seconds = time.perf_counter() - t0
    drop = {"id", "segmentation", "area", "iscrowd"}
    records = [{k: v for k, v in a.items() if k not in drop} for a in raw]
    if stray := {r["image_id"] for r in records} - set(query):
        raise SystemExit(f"P returned predictions for {len(stray)} images outside the query set")
    (out / "predictions.json").write_text(json.dumps(records))

    in_val = set(val)
    val_records = [r for r in records if r["image_id"] in in_val]
    agnostic = {
        "images": coco["images"],
        "categories": [{"id": 1, "name": "object"}],
        "annotations": [a | {"category_id": 1} for a in coco["annotations"]],
    }
    metrics = coco_metrics(coco, val_records, val) | {
        "class_agnostic": coco_metrics(agnostic, [r | {"category_id": 1} for r in val_records], val)
    }
    (out / "metrics_val.json").write_text(json.dumps(metrics, indent=1))
    provenance = {
        "key": key,
        **key_src,
        "support_dir": str(e_dir),
        "l0_sha256": e_prov["l0"]["sha256"],
        "n_query": len(query),
        "n_val": len(val),
        "n_predictions": len(records),
        "seconds": round(seconds, 1),
        "git": git_state(),
    }
    (out / "provenance.json").write_text(json.dumps(provenance, indent=1))
    print(f"{out}: {len(records)} predictions, {seconds / 60:.1f} min")
    print(json.dumps({k: round(metrics[k], 4) for k in ("mAP50_95", "mAP50", "AR100")}))


if __name__ == "__main__":
    main()
