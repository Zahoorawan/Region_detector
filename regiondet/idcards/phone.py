"""Make a flat card look like a phone photo of a card: placed on a surface, tilted
(perspective), with glare, shadow, blur, noise and JPEG. The mask goes through exactly the
same warp, so the label stays aligned."""
from __future__ import annotations

import random

import cv2
import numpy as np

from ..augment.degrade import jpeg
from ..data.sources import synthetic_photo


def _surface(h: int, w: int, rng: random.Random, backgrounds: list[np.ndarray] | None):
    if backgrounds and rng.random() < 0.6:
        bg = rng.choice(backgrounds)
        return cv2.resize(bg, (w, h), interpolation=cv2.INTER_AREA)
    if rng.random() < 0.5:  # wood/table-like stripes
        base = np.array([rng.randint(60, 200) for _ in range(3)], np.float32)
        xx = np.arange(w, dtype=np.float32)[None, :, None]
        tex = base + 18 * np.sin(xx / rng.uniform(6, 30) + rng.random() * 6)
        img = np.repeat(tex, h, 0)
        return np.clip(img + np.random.default_rng(rng.randrange(2**31)).normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    return synthetic_photo(rng, h, w)


def place(card: np.ndarray, mask: np.ndarray, rng: random.Random, out_long: int = 1024,
          backgrounds: list[np.ndarray] | None = None):
    """The scene in front of the camera: card on a surface, tilted, lit. The same rng state gives
    the same scene, so two versions of a card can be photographed in exactly the same way."""
    ch, cw = card.shape[:2]
    W = out_long
    H = int(out_long * rng.uniform(0.72, 1.33))
    scene = _surface(H, W, rng, backgrounds)
    # card size in the photo
    scale = rng.uniform(0.55, 0.85) * min(W / cw, H / ch)
    tw, th = cw * scale, ch * scale
    cx, cy = W / 2 + rng.uniform(-0.08, 0.08) * W, H / 2 + rng.uniform(-0.08, 0.08) * H
    j = lambda: rng.uniform(-0.07, 0.07) * min(tw, th)  # noqa: E731  corner jitter = perspective
    dst = np.float32([[cx - tw / 2 + j(), cy - th / 2 + j()], [cx + tw / 2 + j(), cy - th / 2 + j()],
                      [cx + tw / 2 + j(), cy + th / 2 + j()], [cx - tw / 2 + j(), cy + th / 2 + j()]])
    ang = np.deg2rad(rng.uniform(-8, 8))
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]], np.float32)
    dst = (dst - [cx, cy]) @ R.T + [cx, cy]
    src = np.float32([[0, 0], [cw, 0], [cw, ch], [0, ch]])
    Hm = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
    warped = cv2.warpPerspective(card, Hm, (W, H), flags=cv2.INTER_LINEAR)
    area = cv2.warpPerspective(np.ones((ch, cw), np.float32), Hm, (W, H), flags=cv2.INTER_LINEAR)
    wmask = cv2.warpPerspective(mask.astype(np.float32), Hm, (W, H), flags=cv2.INTER_LINEAR)
    # soft drop shadow
    shadow = cv2.GaussianBlur(np.roll(area, (rng.randint(3, 12), rng.randint(3, 12)), (0, 1)), (0, 0), 6)
    img = scene.astype(np.float32) * (1 - 0.35 * shadow[..., None])
    img = img * (1 - area[..., None]) + warped.astype(np.float32) * area[..., None]
    # lighting: global tint + glare spot
    img *= rng.uniform(0.8, 1.15)
    if rng.random() < 0.6:
        gy, gx = rng.uniform(0, H), rng.uniform(0, W)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        r = rng.uniform(0.08, 0.3) * max(H, W)
        glare = np.exp(-((yy - gy) ** 2 + (xx - gx) ** 2) / (2 * r * r)) * rng.uniform(40, 120)
        img += glare[..., None]
    return np.clip(img, 0, 255).astype(np.uint8), (wmask > 0.5).astype(np.float32)


def phone_photo(card: np.ndarray, mask: np.ndarray, rng: random.Random, out_long: int = 1024,
                backgrounds: list[np.ndarray] | None = None):
    img, wmask = place(card, mask, rng, out_long, backgrounds)
    if rng.random() < 0.5:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.4, 1.4))
    if rng.random() < 0.3:  # slight motion blur
        k = rng.choice([3, 5, 7]); kern = np.zeros((k, k), np.float32); kern[k // 2] = 1 / k
        img = cv2.filter2D(img, -1, kern)
    noise = np.random.default_rng(rng.randrange(2**31)).normal(0, rng.uniform(1, 5), img.shape)
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    img = jpeg(img, rng.randint(60, 95))
    return img, wmask
