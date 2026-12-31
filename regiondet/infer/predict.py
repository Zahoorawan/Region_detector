"""Predict one photo: overall 'edited' probability + a heatmap at the photo's own size.

Run: python -m regiondet.infer.predict photo.jpg --out out/   (add --kind idcard for a card)
Writes <name>_heatmap.png (overlay), <name>_mask.png (binary) and prints JSON.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from ..data.dataset import letterbox
from ..model.hybrid import load_checkpoint
from .zoom import zoom_predict


class Predictor:
    def __init__(self, checkpoint: str | Path, device: str | None = None, threshold: float = 0.5):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, ck = load_checkpoint(checkpoint, self.device)
        self.size = int(ck.get("image_size", 512))
        self.threshold = threshold
        self.card_settings = ck.get("card_settings")  # set by eval/calibrate_cards.py
        self.info = {"model_cfg": ck.get("model_cfg"), "train_info": ck.get("extra")}

    @torch.no_grad()
    def __call__(self, rgb: np.ndarray, kind: str = "photo") -> dict:
        """kind="idcard" also checks zoomed-in sections, if the checkpoint was trained for that."""
        if kind == "idcard" and self.card_settings:
            return self._result(*zoom_predict(self.model, rgb, self.size, self.device, settings=self.card_settings))
        h, w = rgb.shape[:2]
        img, _, _ = letterbox(rgb, np.zeros((h, w), np.float32), self.size)
        x = torch.from_numpy(img).permute(2, 0, 1)[None].float().div(255).to(self.device)
        out = self.model(x)
        prob = torch.sigmoid(out["mask_logits"].float())[0, 0].cpu().numpy()
        s = self.size / max(h, w)
        nh, nw = max(1, round(h * s)), max(1, round(w * s))
        heat = cv2.resize(prob[:nh, :nw], (w, h), interpolation=cv2.INTER_LINEAR)
        score = float(torch.sigmoid(out["image_logit"].float())[0])
        return self._result(heat, score)

    def _result(self, heat, score) -> dict:
        return {"edited_probability": score, "edited": score >= self.threshold, "heatmap": heat,
                "mask": (heat >= self.threshold).astype(np.uint8),
                "edited_area_fraction": float((heat >= self.threshold).mean())}


def overlay(rgb: np.ndarray, heat: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    colour = cv2.applyColorMap((np.clip(heat, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
    a = (alpha * np.clip(heat * 1.5, 0, 1))[..., None]
    return (rgb * (1 - a) + colour * a).astype(np.uint8)


def main(argv=None):
    from ..utils.config import default_checkpoint
    from ..utils.io import load_rgb, save_mask, save_rgb

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--checkpoint", default=str(default_checkpoint()))
    ap.add_argument("--out", default="predictions")
    ap.add_argument("--kind", choices=["photo", "idcard"], default="photo")
    ap.add_argument("--threshold", type=float, default=0.5)
    a = ap.parse_args(argv)
    pred = Predictor(a.checkpoint, threshold=a.threshold)
    out = Path(a.out)
    for p in a.images:
        rgb = load_rgb(p)
        r = pred(rgb, a.kind)
        stem = Path(p).stem
        save_rgb(overlay(rgb, r["heatmap"]), out / f"{stem}_heatmap.png")
        save_mask(r["mask"].astype(np.float32), out / f"{stem}_mask.png")
        print(json.dumps({"image": p, "edited_probability": round(r["edited_probability"], 4),
                          "edited": bool(r["edited"]), "edited_area_fraction": round(r["edited_area_fraction"], 4)}))


if __name__ == "__main__":
    main()
