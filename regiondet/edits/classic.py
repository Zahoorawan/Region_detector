"""License-free classic edits (our own code on OpenCV and Pillow, both permissive).

copy_move      copy a patch from the same photo to another place
splice         paste a patch from a different licensed photo
text_replace   cover a box with matching background and write new text
object_removal remove a region with OpenCV inpainting (Telea / Navier-Stokes)
"""
from __future__ import annotations

import random
import string

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ..utils.fonts import get_font
from .base import Edit, EditResult, composite, true_change_mask
from .regions import bbox, feather, random_region


def _shift_mask(mask: np.ndarray, dy: int, dx: int) -> np.ndarray:
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    h, w = mask.shape
    return cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)


class CopyMove(Edit):
    name = "copy_move"

    def __call__(self, image, rng, **ctx):
        h, w = image.shape[:2]
        dst = random_region(h, w, rng, 0.005, 0.08)
        y0, x0, y1, x1 = bbox(dst)
        bh, bw = y1 - y0, x1 - x0
        # source location: anywhere else that fits
        sy = rng.randint(0, h - bh)
        sx = rng.randint(0, w - bw)
        dy, dx = y0 - sy, x0 - sx
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        moved = cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        if rng.random() < 0.3:  # small brightness change, as in real tampering
            moved = np.clip(moved.astype(np.float32) * rng.uniform(0.9, 1.1), 0, 255).astype(np.uint8)
        soft = feather(dst, rng.choice([0, 0, 1, 2]))
        out = composite(image, moved, soft)
        return EditResult(out, true_change_mask(image, out, soft > 0), self.name,
                          {"source_offset": [int(dy), int(dx)]})


class Splice(Edit):
    name = "splice"

    def __call__(self, image, rng, donor: np.ndarray | None = None, donor_info: dict | None = None, **ctx):
        if donor is None:
            raise ValueError("splice needs a donor photo")
        h, w = image.shape[:2]
        donor = cv2.resize(donor, (w, h), interpolation=cv2.INTER_AREA)
        dst = random_region(h, w, rng, 0.01, 0.12)
        y0, x0, y1, x1 = bbox(dst)
        bh, bw = y1 - y0, x1 - x0
        sy, sx = rng.randint(0, h - bh), rng.randint(0, w - bw)
        M = np.float32([[1, 0, x0 - sx], [0, 1, y0 - sy]])
        moved = cv2.warpAffine(donor, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        if rng.random() < 0.5:  # colour-match the patch to its surroundings a little
            ring = (cv2.dilate(dst.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0) & (dst < 0.5)
            if ring.any():
                tgt = image[ring].mean(0)
                src = moved[dst > 0.5].mean(0)
                moved = np.clip(moved.astype(np.float32) + (tgt - src) * 0.5, 0, 255).astype(np.uint8)
        soft = feather(dst, rng.choice([0, 1, 2, 3]))
        out = composite(image, moved, soft)
        return EditResult(out, true_change_mask(image, out, soft > 0), self.name,
                          {"donor": (donor_info or {}).get("id")})


def random_text(rng: random.Random) -> str:
    kind = rng.choice(["word", "number", "date", "price"])
    if kind == "word":
        return "".join(rng.choice(string.ascii_uppercase) for _ in range(rng.randint(3, 10)))
    if kind == "number":
        return "".join(rng.choice(string.digits) for _ in range(rng.randint(3, 9)))
    if kind == "date":
        return f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/{rng.randint(1960, 2035)}"
    return f"{rng.randint(1, 99999)}.{rng.randint(0, 99):02d}"


def draw_text_box(image: np.ndarray, box: tuple[int, int, int, int], text: str, rng: random.Random,
                  bg: tuple | None = None, fg: tuple | None = None, font_kind: str = "regular"):
    """Paint `box` (y0, x0, y1, x1) with a background colour and write `text` in it.
    Returns the new image and the mask of the painted box."""
    y0, x0, y1, x1 = box
    patch = image[y0:y1, x0:x1]
    if bg is None:
        bg = tuple(int(v) for v in np.median(patch.reshape(-1, 3), 0))
    if fg is None:
        lum = 0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2]
        fg = (20, 20, 20) if lum > 128 else (235, 235, 235)
    im = Image.fromarray(image.copy())
    d = ImageDraw.Draw(im)
    d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=bg)
    size = max(8, int((y1 - y0) * rng.uniform(0.6, 0.85)))
    font = get_font(size, font_kind)
    d.text((x0 + 2, y0 + (y1 - y0 - size) // 2), text, fill=fg, font=font)
    out = np.array(im)
    mask = np.zeros(image.shape[:2], np.float32)
    mask[y0:y1, x0:x1] = 1
    return out, mask


class TextReplace(Edit):
    name = "text_replace"

    def __call__(self, image, rng, **ctx):
        h, w = image.shape[:2]
        bh = int(np.clip(h * rng.uniform(0.03, 0.08), 10, h // 3))
        bw = int(np.clip(bh * rng.uniform(3, 9), 20, w - 2))
        y0, x0 = rng.randint(0, h - bh), rng.randint(0, w - bw)
        text = random_text(rng)
        out, allowed = draw_text_box(image, (y0, x0, y0 + bh, x0 + bw), text, rng)
        return EditResult(out, true_change_mask(image, out, allowed), self.name, {"text": text})


class ObjectRemoval(Edit):
    name = "object_removal"

    def __call__(self, image, rng, **ctx):
        h, w = image.shape[:2]
        region = random_region(h, w, rng, 0.005, 0.1)
        method = rng.choice([cv2.INPAINT_TELEA, cv2.INPAINT_NS])
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        filled = cv2.inpaint(bgr, (region * 255).astype(np.uint8), rng.choice([3, 5, 9]), method)
        out = composite(image, cv2.cvtColor(filled, cv2.COLOR_BGR2RGB), region)
        return EditResult(out, true_change_mask(image, out, region), self.name,
                          {"method": "telea" if method == cv2.INPAINT_TELEA else "ns"})
