"""Real-world damage applied to photos so the detector works on messy customer images.

Every function takes (image uint8 HxWx3, mask float HxW) and returns both, so geometry
changes (resize) keep the mask aligned with the image.
"""
from __future__ import annotations

import io
import random

import cv2
import numpy as np
from PIL import Image


def jpeg(img: np.ndarray, quality: int) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    return np.array(Image.open(buf).convert("RGB"))


def resize_round_trip(img: np.ndarray, scale: float) -> np.ndarray:
    """Shrink then enlarge back (loses fine detail, like a re-shared photo)."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(8, int(w * scale)), max(8, int(h * scale))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def resize_to(img: np.ndarray, mask: np.ndarray, scale: float):
    h, w = img.shape[:2]
    size = (max(8, int(w * scale)), max(8, int(h * scale)))
    img2 = cv2.resize(img, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    mask2 = cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_NEAREST)
    return img2, mask2


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma)


def gaussian_noise(img: np.ndarray, std: float, rng: random.Random | None = None) -> np.ndarray:
    seed = (rng or random).randrange(2**31)
    noise = np.random.default_rng(seed).normal(0, std, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def chat_app(img: np.ndarray, mask: np.ndarray, long_side: int = 1600, quality: int = 70):
    """Rough stand-in for what WhatsApp-style apps do: cap the long side, then JPEG ~70."""
    h, w = img.shape[:2]
    if max(h, w) > long_side:
        img, mask = resize_to(img, mask, long_side / max(h, w))
    return jpeg(img, quality), mask


def random_degrade(img: np.ndarray, mask: np.ndarray, rng: random.Random, strength: float = 1.0):
    """Training-time augmentation: a random mix of the above, applied to edited AND clean
    images alike, so damage alone never tells the model 'edited'."""
    ops = []
    if rng.random() < 0.3 * strength:
        img = gaussian_blur(img, rng.uniform(0.3, 1.2)); ops.append("blur")
    if rng.random() < 0.3 * strength:
        img = resize_round_trip(img, rng.uniform(0.5, 0.9)); ops.append("resize")
    if rng.random() < 0.2 * strength:
        img = gaussian_noise(img, rng.uniform(1, 5), rng); ops.append("noise")
    if rng.random() < 0.6 * strength:
        q = rng.randint(50, 95)
        img = jpeg(img, q); ops.append(f"jpeg{q}")
    return img, mask, ops


# Fixed settings used by the robustness test in eval/ (name -> function(img, mask)).
ROBUSTNESS_TESTS = {
    "none": lambda i, m: (i, m),
    "jpeg90": lambda i, m: (jpeg(i, 90), m),
    "jpeg70": lambda i, m: (jpeg(i, 70), m),
    "jpeg50": lambda i, m: (jpeg(i, 50), m),
    "resize0.75": lambda i, m: resize_to(i, m, 0.75),
    "resize0.5": lambda i, m: resize_to(i, m, 0.5),
    "chat_app": lambda i, m: chat_app(i, m, long_side=800, quality=70),
}
