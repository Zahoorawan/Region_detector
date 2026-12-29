"""Small helpers for images, masks and JSONL manifests."""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
from PIL import Image, ImageOps


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:  # pragma: no cover
        pass


def load_rgb(path: str | Path) -> np.ndarray:
    """Load as RGB uint8 HxWx3, honouring EXIF rotation."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        return np.array(im.convert("RGB"))


def save_rgb(arr: np.ndarray, path: str | Path, quality: int | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(arr.astype(np.uint8))
    if path.suffix.lower() in (".jpg", ".jpeg"):
        im.save(path, quality=quality or 95)
    else:
        im.save(path)


def load_mask(path: str | Path | None, shape: tuple[int, int] | None = None) -> np.ndarray:
    """Masks are stored as 8-bit PNG (0 or 255). Returns float32 HxW in [0, 1].
    path=None means a clean (unedited) image: an all-zero mask of `shape`."""
    if path is None:
        assert shape is not None
        return np.zeros(shape, np.float32)
    with Image.open(path) as im:
        return (np.array(im.convert("L")) > 127).astype(np.float32)


def save_mask(mask: np.ndarray, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(((mask > 0.5) * 255).astype(np.uint8)).save(path)


def resize_long_side(arr: np.ndarray, long_side: int) -> np.ndarray:
    h, w = arr.shape[:2]
    s = long_side / max(h, w)
    if abs(s - 1) < 1e-6:
        return arr
    im = Image.fromarray(arr)
    return np.array(im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC))


def write_jsonl(rows: Iterable[dict], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)
