"""Portraits for mock cards.

No face dataset was found whose licence clearly allows commercial use and generating
ID-style cards (FFHQ is non-commercial, for example), so by default the cards use
placeholder silhouettes drawn by our own code. If you have portraits you are allowed to use
for this (for example photos of consenting people with written permission), put them in a
folder and set idcards.faces_dir in the config; the folder's licence is recorded per card.
"""
from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np

from ..utils.io import load_rgb


def silhouette(h: int, w: int, rng: random.Random) -> np.ndarray:
    bg = np.array([rng.randint(150, 235) for _ in range(3)], np.uint8)
    img = np.ones((h, w, 3), np.uint8) * bg
    # soft vertical gradient like a studio backdrop
    grad = np.linspace(-18, 18, h)[:, None, None]
    img = np.clip(img.astype(np.float32) + grad, 0, 255).astype(np.uint8)
    skin = tuple(int(v) for v in rng.choice([(90, 60, 45), (150, 110, 85), (200, 160, 130), (120, 85, 60),
                                              (225, 190, 160)]))
    cloth = tuple(rng.randint(10, 120) for _ in range(3))
    hair = tuple(rng.randint(5, 70) for _ in range(3))
    cx = w // 2 + rng.randint(-w // 20, w // 20)
    head_r = (int(w * rng.uniform(0.20, 0.26)), int(h * rng.uniform(0.17, 0.22)))
    cy = int(h * rng.uniform(0.36, 0.42))
    cv2.ellipse(img, (cx, h + int(h * 0.05)), (int(w * 0.48), int(h * 0.38)), 0, 180, 360, cloth, -1)
    cv2.rectangle(img, (cx - head_r[0] // 2, cy), (cx + head_r[0] // 2, cy + int(head_r[1] * 1.6)), skin, -1)
    cv2.ellipse(img, (cx, cy - head_r[1] // 3), (head_r[0] + 3, head_r[1]), 0, 180, 360, hair, -1)
    cv2.ellipse(img, (cx, cy), head_r, 0, 0, 360, skin, -1)
    noise = np.random.default_rng(rng.randrange(2**31)).normal(0, 3, img.shape)
    return np.clip(cv2.GaussianBlur(img, (0, 0), 1.0) + noise, 0, 255).astype(np.uint8)


class FacePool:
    def __init__(self, faces_dir: str | None = None, licence: str = ""):
        self.files = []
        self.licence = licence
        if faces_dir:
            self.files = sorted(p for p in Path(faces_dir).rglob("*")
                                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})

    def get(self, h: int, w: int, rng: random.Random) -> tuple[np.ndarray, dict]:
        if self.files:
            p = rng.choice(self.files)
            img = load_rgb(p)
            # centre crop to the box aspect
            ih, iw = img.shape[:2]
            target = w / h
            if iw / ih > target:
                nw = int(ih * target); x0 = (iw - nw) // 2; img = img[:, x0:x0 + nw]
            else:
                nh = int(iw / target); y0 = (ih - nh) // 2; img = img[y0:y0 + nh]
            return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA), {"face": p.name, "face_licence": self.licence}
        return silhouette(h, w, rng), {"face": "placeholder_silhouette", "face_licence": "our own code"}
