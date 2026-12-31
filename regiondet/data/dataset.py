"""PyTorch dataset that reads manifest.jsonl files (photos and/or ID cards).

Each item: image tensor 3xSxS (0..1), mask 1xSxS, label (0/1). Real-world damage is added on
the fly in training (augment/degrade.py) to clean and edited images alike.
"""
from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from ..augment.degrade import random_degrade
from ..utils.io import load_mask, load_rgb, read_jsonl
from .zoom import random_zoom


def load_rows(manifests: list[str | Path], split: str | None) -> list[dict]:
    rows = []
    for m in manifests:
        m = Path(m)
        if not m.exists():
            continue
        for r in read_jsonl(m):
            if split is None or r["split"] == split:
                r = dict(r)
                r["_root"] = str(m.parent)
                rows.append(r)
    return rows


def letterbox(img: np.ndarray, mask: np.ndarray, size: int):
    """Resize the long side to `size` and pad to a square (pad pixels: mask 0, valid 0)."""
    h, w = img.shape[:2]
    s = size / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    mask = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
    out_i = np.zeros((size, size, 3), np.uint8)
    out_m = np.zeros((size, size), np.float32)
    valid = np.zeros((size, size), np.float32)
    out_i[:nh, :nw], out_m[:nh, :nw], valid[:nh, :nw] = img, mask, 1
    return out_i, out_m, valid


class EditDataset(Dataset):
    def __init__(self, manifests, split, size=512, train=False, degrade_prob=0.0, seed=0, rows=None,
                 zoom_prob=0.0):
        self.rows = rows if rows is not None else load_rows(manifests, split)
        self.size, self.train, self.degrade_prob, self.seed = size, train, degrade_prob, seed
        self.zoom_prob = zoom_prob  # share of ID card samples shown as a zoomed-in section
        # Shared memory: loader workers keep their own copy of the dataset, so a plain number set
        # here would never reach them and every epoch would repeat the same random damage.
        self._epoch = torch.zeros(1, dtype=torch.long).share_memory_()

    @property
    def epoch(self) -> int:
        return int(self._epoch[0])

    @epoch.setter
    def epoch(self, v: int):
        self._epoch[0] = int(v)

    def __len__(self):
        return len(self.rows)

    def read(self, i):
        r = self.rows[i]
        root = Path(r["_root"])
        img = load_rgb(root / r["image"])
        mask = load_mask(root / r["mask"] if r.get("mask") else None, img.shape[:2])
        return img, mask, r

    def __getitem__(self, i):
        img, mask, r = self.read(i)
        rng = random.Random(hash((self.seed, self.epoch, i)) if self.train else (self.seed, i).__hash__())
        label, card = r["label"], r.get("kind", "photo") == "idcard"
        if self.train:
            if rng.random() < 0.5 and not card:  # mirrored text never happens on a real card
                img, mask = img[:, ::-1].copy(), mask[:, ::-1].copy()
            if rng.random() < self.degrade_prob:
                img, mask, _ = random_degrade(img, mask, rng)
            if card and rng.random() < self.zoom_prob:
                img, mask, label = random_zoom(img, mask, rng)
        img, mask, valid = letterbox(img, mask, self.size)
        return {
            "image": torch.from_numpy(img).permute(2, 0, 1).float() / 255.0,
            "mask": torch.from_numpy(mask)[None],
            "valid": torch.from_numpy(valid)[None],
            "label": torch.tensor(float(label)),
            "kind": r.get("kind", "photo"),
            "edit_type": r.get("edit_type", "none"),
        }


class MixSampler(Sampler):
    """Every ID card row, plus a new random part of the photos each epoch."""

    def __init__(self, rows, photo_fraction: float = 1.0, seed: int = 0):
        self.cards = [i for i, r in enumerate(rows) if r.get("kind", "photo") == "idcard"]
        self.photos = [i for i, r in enumerate(rows) if r.get("kind", "photo") != "idcard"]
        self.n_photos = round(len(self.photos) * photo_fraction)
        self.seed, self.epoch = seed, 0

    def __len__(self):
        return len(self.cards) + self.n_photos

    def __iter__(self):
        rng = random.Random(self.seed * 1000003 + self.epoch)
        idx = self.cards + rng.sample(self.photos, self.n_photos)
        rng.shuffle(idx)
        return iter(idx)
