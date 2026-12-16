"""Image embeddings for label-free diversity selection (docs/Diversity_Plan.md; D51, D52).

Frozen DINOv2 ViT-L/14 (D51), loaded through torch.hub as SAM3-FSOD does. Each export image is
resized whole to 252 x 448 (H x W, multiples of the 14 px patch; UDD is 16:9) with ImageNet
normalisation; the embedding is the model's normalised CLS token (x_norm_clstoken), 1,024-d, not
L2-normalised here. No labels are read.

Writes <cache-root>/<dataset>_<version>/dinov2_vitl14_<key>/ (e.g. udd_v1 for datasets/udd/v1):
    features.npy     float32 [n_images, 1024], rows in image_ids.json order
    image_ids.json   every image id of the export (all splits)
    provenance.json  written last: marks the entry complete; the key hashes the model, input
                     size, weights SHA-256 and the export's provenance.json
    run_invocation.json
"""

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from odal.cli import git_state, write_invocation
from odal.datasets import load_export, sha256

MODEL = "dinov2_vitl14"
SIZE = (252, 448)  # H, W
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def load_model() -> tuple[torch.nn.Module, Path]:
    """The frozen DINOv2 model on the GPU, and its weights file (for cache keys)."""
    model = torch.hub.load("facebookresearch/dinov2", MODEL).cuda().eval()
    return model, Path(torch.hub.get_dir()) / "checkpoints" / f"{MODEL}_pretrain.pth"


def embed(model: torch.nn.Module, paths: list[Path], batch: int = 32) -> np.ndarray:
    """float32 [len(paths), 1024]: each image resized whole to SIZE, its normalised CLS token."""
    mean, std = torch.tensor(MEAN).view(3, 1, 1), torch.tensor(STD).view(3, 1, 1)

    def load(path: Path) -> torch.Tensor:
        im = Image.open(path).convert("RGB").resize(SIZE[::-1], Image.BICUBIC)
        return (torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 255 - mean) / std

    feats = []
    with torch.inference_mode():
        for i in range(0, len(paths), batch):
            x = torch.stack([load(path) for path in paths[i : i + batch]])
            feats.append(model.forward_features(x.cuda())["x_norm_clstoken"].float().cpu())
    return torch.cat(feats).numpy()


def main() -> None:
    p = argparse.ArgumentParser(description="Cache frozen DINOv2 embeddings of an export's images")
    p.add_argument("--dataset-root", type=Path, required=True)
    p.add_argument("--images-dir", type=Path, help="default: <dataset-root>/images")
    p.add_argument("--cache-root", type=Path, default=Path("outputs/cache/features"))
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--force", action="store_true", help="delete an incomplete cache entry")
    args = p.parse_args()
    root = args.dataset_root
    images_dir = args.images_dir or root / "images"
    coco, _ = load_export(root)
    images = coco["images"]

    model, weights = load_model()
    key_src = {
        "model": MODEL,
        "input_hw": SIZE,
        "weights_sha256": sha256(weights),
        "dataset_provenance_sha256": sha256(root / "provenance.json"),
    }
    key = hashlib.sha256(json.dumps(key_src, sort_keys=True).encode()).hexdigest()[:12]
    out = args.cache_root / f"{root.parent.name}_{root.name}" / f"{MODEL}_{key}"
    if (out / "provenance.json").exists():
        print(f"cached: {out}")
        return
    if out.exists():
        if not args.force:
            raise SystemExit(f"{out} is incomplete (no provenance.json); pass --force to redo it")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    write_invocation(out, args)

    t0 = time.perf_counter()
    feats = embed(model, [images_dir / im["file_name"] for im in images], args.batch)
    np.save(out / "features.npy", feats)
    (out / "image_ids.json").write_text(json.dumps([im["id"] for im in images]))
    provenance = {
        "key": key,
        **key_src,
        "dataset_root": str(root),
        "n_images": len(images),
        "seconds": round(time.perf_counter() - t0, 1),
        "git": git_state(),
    }
    (out / "provenance.json").write_text(json.dumps(provenance, indent=1))
    print(f"{out}: {len(images)} images")
