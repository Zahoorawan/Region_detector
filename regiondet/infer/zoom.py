"""Check an ID card in zoomed-in sections as well as whole, and join the answers."""
from __future__ import annotations

import cv2
import numpy as np
import torch

from ..data.dataset import letterbox
from ..data.zoom import TILE_FRAC, tile_boxes

DEFAULTS = {"frac": TILE_FRAC, "overlap": 0.25, "score": "blend", "heat": "mean", "logit_shift": 0.0}
SCORE_MODES = ("full", "max", "top2", "blend")
HEAT_MODES = ("full", "tiles", "mean", "max")


def _run(model, imgs, size, device, amp_dtype, batch_size):
    """-> list of heatmaps at each image's own size, and the image logits."""
    heats, logits = [], []
    for i in range(0, len(imgs), batch_size):
        chunk = imgs[i:i + batch_size]
        x = np.stack([letterbox(a, np.zeros(a.shape[:2], np.float32), size)[0] for a in chunk])
        x = torch.from_numpy(x).permute(0, 3, 1, 2).float().div(255).to(device)
        with torch.autocast(device_type=device.split(":")[0], dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(x)
        p = np.nan_to_num(torch.sigmoid(out["mask_logits"].float()).cpu().numpy()[:, 0])
        logits += np.nan_to_num(out["image_logit"].float().cpu().numpy()).tolist()
        for a, q in zip(chunk, p):
            h, w = a.shape[:2]
            s = size / max(h, w)
            q = q[:max(1, round(h * s)), :max(1, round(w * s))]
            heats.append(cv2.resize(q, (w, h), interpolation=cv2.INTER_LINEAR))
    return heats, logits


@torch.no_grad()
def zoom_raw(model, rgb, size, device, amp_dtype=None, batch_size=8, frac=TILE_FRAC, overlap=0.25):
    """Whole-image and section results before they are joined."""
    h, w = rgb.shape[:2]
    boxes = tile_boxes(h, w, frac, overlap)
    heats, logits = _run(model, [rgb] + [rgb[a:c, b:d] for a, b, c, d in boxes], size, device, amp_dtype, batch_size)
    acc, wsum = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    for (y0, x0, y1, x1), q in zip(boxes, heats[1:]):
        # sections count less near their borders, where they see less of the surroundings
        wt = np.outer(np.hanning(y1 - y0 + 2)[1:-1], np.hanning(x1 - x0 + 2)[1:-1]).astype(np.float32) + 0.05
        acc[y0:y1, x0:x1] += q * wt
        wsum[y0:y1, x0:x1] += wt
    return {"full_heat": heats[0], "tile_heat": acc / wsum, "full_logit": logits[0], "tile_logits": logits[1:]}


def join_score(raw: dict, mode: str) -> float:
    t = sorted(raw["tile_logits"], reverse=True)
    if mode == "full":
        return raw["full_logit"]
    if mode == "max":
        return t[0]
    if mode == "top2":
        return float(np.mean(t[:2]))
    if mode == "blend":
        return 0.5 * (raw["full_logit"] + t[0])
    raise ValueError(mode)


def join_heat(raw: dict, mode: str) -> np.ndarray:
    f, t = raw["full_heat"], raw["tile_heat"]
    return {"full": lambda: f, "tiles": lambda: t, "mean": lambda: (f + t) / 2,
            "max": lambda: np.maximum(f, t)}[mode]()


def zoom_predict(model, rgb, size, device, amp_dtype=None, settings: dict | None = None, batch_size=8):
    """-> (heatmap at the photo's size, edited probability). `logit_shift` is the tuned threshold,
    moved so that 0.5 is the decision point."""
    s = {**DEFAULTS, **(settings or {})}
    raw = zoom_raw(model, rgb, size, device, amp_dtype, batch_size, s["frac"], s["overlap"])
    z = join_score(raw, s["score"]) - float(s["logit_shift"])
    return join_heat(raw, s["heat"]), float(1 / (1 + np.exp(-np.clip(z, -50, 50))))
