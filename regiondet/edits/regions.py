"""Pick the region to edit. Every region is a binary mask, which becomes the label.

Shapes: rectangle, ellipse, random polygon, brush stroke. Sizes are drawn so we get many
small edits too (a changed date or face is small), which is what buyers care about.
"""
from __future__ import annotations

import random

import cv2
import numpy as np


def _size(rng: random.Random, h: int, w: int, min_frac: float, max_frac: float):
    area = rng.uniform(min_frac, max_frac) * h * w
    aspect = rng.uniform(0.4, 2.5)
    rh = int(np.clip(np.sqrt(area / aspect), 8, h - 2))
    rw = int(np.clip(np.sqrt(area * aspect), 8, w - 2))
    y = rng.randint(0, h - rh)
    x = rng.randint(0, w - rw)
    return y, x, rh, rw


def random_region(h: int, w: int, rng: random.Random, min_frac: float = 0.005,
                  max_frac: float = 0.15, shape: str | None = None) -> np.ndarray:
    shape = shape or rng.choice(["rect", "ellipse", "polygon", "polygon", "brush"])
    m = np.zeros((h, w), np.uint8)
    y, x, rh, rw = _size(rng, h, w, min_frac, max_frac)
    if shape == "rect":
        m[y:y + rh, x:x + rw] = 1
    elif shape == "ellipse":
        cv2.ellipse(m, (x + rw // 2, y + rh // 2), (max(2, rw // 2), max(2, rh // 2)),
                    rng.uniform(0, 180), 0, 360, 1, -1)
    elif shape == "polygon":
        cx, cy = x + rw / 2, y + rh / 2
        n = rng.randint(5, 10)
        angles = sorted(rng.uniform(0, 2 * np.pi) for _ in range(n))
        pts = [(cx + np.cos(a) * rw / 2 * rng.uniform(0.5, 1.0),
                cy + np.sin(a) * rh / 2 * rng.uniform(0.5, 1.0)) for a in angles]
        cv2.fillPoly(m, [np.array(pts, np.int32)], 1)
    else:  # brush stroke
        pts = [(x + rng.randint(0, rw), y + rng.randint(0, rh)) for _ in range(rng.randint(3, 6))]
        thick = max(4, int(min(rh, rw) * rng.uniform(0.15, 0.35)))
        for a, b in zip(pts, pts[1:]):
            cv2.line(m, a, b, 1, thick)
    if m.sum() < 16:  # degenerate: fall back to a rectangle
        m[y:y + rh, x:x + rw] = 1
    return m.astype(np.float32)


def bbox(mask: np.ndarray):
    ys, xs = np.where(mask > 0.5)
    return int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1


def feather(mask: np.ndarray, px: int) -> np.ndarray:
    """Soft edge for blending. The label stays the hard mask (dilated by `px` at most)."""
    if px <= 0:
        return mask.astype(np.float32)
    k = 2 * px + 1
    return np.clip(cv2.GaussianBlur(mask.astype(np.float32), (k, k), px / 2), 0, 1)


def dilate(mask: np.ndarray, px: int) -> np.ndarray:
    if px <= 0:
        return mask
    k = np.ones((2 * px + 1, 2 * px + 1), np.uint8)
    return cv2.dilate((mask > 0.5).astype(np.uint8), k).astype(np.float32)
