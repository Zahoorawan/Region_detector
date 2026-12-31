"""Extract frozen CLIP features for a manifest and cache them to disk.

python -m regiondet.whole_image.features --manifest data/train_openfake.csv --out features/train.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .augment import eval_transform, train_transform
from .config import DEFAULT_BACKBONE
from .data import ManifestDataset, read_manifest
from .model import Detector, autocast, load_clip_vision, pick_device


@torch.no_grad()
def extract(model: Detector, rows, transform, device: str, batch_size: int = 64,
            workers: int = 2) -> np.ndarray:
    loader = DataLoader(ManifestDataset(rows, transform), batch_size=batch_size,
                        shuffle=False, num_workers=workers)
    model.eval().to(device)
    out = []
    for x, _ in tqdm(loader, desc="features"):
        with autocast(device):
            f = model.features(x.to(device))
        out.append(f.float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, model.feature_dim), np.float32)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backbone", default=DEFAULT_BACKBONE)
    ap.add_argument("--aug-copies", type=int, default=0,
                    help="Extra copies of each image with random JPEG/blur/resize, "
                         "so the probe learns to ignore compression")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)

    rows = [r for m in a.manifest for r in read_manifest(m)]
    device = pick_device()
    print(f"{len(rows)} images, device {device}, backbone {a.backbone}")
    model = Detector(load_clip_vision(a.backbone))

    feats = [extract(model, rows, eval_transform(), device, a.batch_size, a.workers)]
    for _ in range(a.aug_copies):
        feats.append(extract(model, rows, train_transform(degrade=True), device,
                             a.batch_size, a.workers))
    n_copies = 1 + a.aug_copies
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        a.out,
        features=np.concatenate(feats).astype(np.float16),
        labels=np.array([r.label for r in rows] * n_copies, dtype=np.int64),
        generators=np.array([r.generator for r in rows] * n_copies),
        copy_index=np.repeat(np.arange(n_copies), len(rows)),
        image_index=np.tile(np.arange(len(rows)), n_copies),
        backbone=np.array(a.backbone),
    )
    print(f"Saved {n_copies * len(rows)} feature rows to {a.out}")


if __name__ == "__main__":
    main()
