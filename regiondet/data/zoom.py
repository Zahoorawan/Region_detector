"""Zoomed-in sections of an image.

A changed date on an ID card is about 32 px tall in a 1024 px photo, but only about 11 px once the
whole photo is shrunk to 384 px. Sections of about 3/8 of the long side keep it near full size.
Section sizes are fractions of the long side, so they mean the same at any photo size.
"""
from __future__ import annotations

import random

import numpy as np

TILE_FRAC = 0.375
MIN_COVER = 0.3  # a section showing less than this share of the edit is ambiguous: draw again


def _starts(length: int, side: int, overlap: float) -> list[int]:
    if side >= length:
        return [0]
    n = int(np.ceil((length - side) / (side * (1 - overlap)))) + 1
    return [int(round(v)) for v in np.linspace(0, length - side, n)]


def tile_boxes(h: int, w: int, frac: float = TILE_FRAC, overlap: float = 0.25) -> list[tuple[int, int, int, int]]:
    """Overlapping (y0, x0, y1, x1) boxes that cover the whole image."""
    side = max(1, round(max(h, w) * frac))
    sh, sw = min(side, h), min(side, w)
    return [(y, x, y + sh, x + sw) for y in _starts(h, sh, overlap) for x in _starts(w, sw, overlap)]


def random_zoom(img: np.ndarray, mask: np.ndarray, rng: random.Random, frac=(0.3, 0.5), focus: float = 0.65):
    """One random section -> (image, mask, label). `focus` is how often a section of an edited image
    is aimed at the edit; the other sections are often clean parts of an edited card."""
    h, w = img.shape[:2]
    total = float(mask.sum())
    aim = total > 0 and rng.random() < focus
    if aim:
        ys, xs = np.where(mask > 0.5)
        by0, by1, bx0, bx1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    for _ in range(10):
        side = max(8, round(max(h, w) * rng.uniform(*frac)))
        sh, sw = min(side, h), min(side, w)

        def start(lo, hi, s, length):
            if aim:  # any position that shows the whole edit (or lies inside it if it is bigger)
                a, b = sorted((hi - s, lo))
                a, b = max(0, min(a, length - s)), max(0, min(b, length - s))
                return rng.randint(a, b)
            return rng.randint(0, length - s)

        y = start(by0, by1, sh, h) if aim else start(0, 0, sh, h)
        x = start(bx0, bx1, sw, w) if aim else start(0, 0, sw, w)
        m = mask[y:y + sh, x:x + sw]
        cover = float(m.sum()) / total if total else 0.0
        if cover == 0 or cover >= MIN_COVER:
            break
    return img[y:y + sh, x:x + sw].copy(), m.copy(), int(cover > 0)
