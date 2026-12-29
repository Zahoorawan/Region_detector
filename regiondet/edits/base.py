"""Common interface for every edit generator.

An edit takes a photo and returns an EditResult: the edited photo plus the exact mask of
every pixel it changed. The mask is the training label, so generators must never change a
pixel outside it (AI backends are composited back for exactly this reason).
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np


@dataclass
class EditResult:
    image: np.ndarray            # uint8 HxWx3
    mask: np.ndarray             # float32 HxW, 1 = changed
    edit_type: str
    info: dict = field(default_factory=dict)  # e.g. donor photo id, backend name, prompt


class Edit:
    name = "base"
    #: True when the generator uses only our own code / permissive libraries (OpenCV, Pillow).
    license_free = True

    def __call__(self, image: np.ndarray, rng: random.Random, **ctx) -> EditResult:
        raise NotImplementedError


def composite(original: np.ndarray, edited: np.ndarray, soft_mask: np.ndarray) -> np.ndarray:
    a = soft_mask[..., None].astype(np.float32)
    return np.clip(original * (1 - a) + edited * a, 0, 255).astype(np.uint8)


def true_change_mask(original: np.ndarray, result: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    """Label = pixels that really differ, limited to the allowed region (guards against
    labelling pixels that a blend left unchanged as 'edited' and vice versa)."""
    diff = np.abs(original.astype(np.int16) - result.astype(np.int16)).max(-1) > 0
    m = (diff & (allowed > 0.5)).astype(np.float32)
    # Keep the region solid: tiny holes where the new pixel happened to match stay labelled.
    if m.sum() > 0:
        import cv2
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        m = (m * (allowed > 0.5)).astype(np.float32)
    return m
