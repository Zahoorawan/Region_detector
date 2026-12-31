"""Check your own images.

python -m regiondet.whole_image.predict --checkpoint regiondet/whole_image/weights path/to/image.jpg my_images/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image

from .augment import multi_crop_tensors
from .model import load_detector, pick_device

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class Predictor:
    def __init__(self, checkpoint: str, device: str | None = None, model=None, info=None):
        self.device = device or pick_device()
        if model is None:
            model, info = load_detector(checkpoint, device=self.device)
        self.model, self.info = model, info or {}
        self.threshold = float(self.info.get("threshold", 0.5))

    @torch.no_grad()
    def prob_ai(self, img: Image.Image) -> float:
        """Probability that the image is AI-generated, averaged over five crops."""
        return sum(self.crop_probs(img)) / 5

    @torch.no_grad()
    def crop_probs(self, img: Image.Image) -> list[float]:
        """One score per crop: top left, top right, bottom left, bottom right, centre."""
        x = multi_crop_tensors(img).to(self.device)
        return torch.sigmoid(self.model(x)).flatten().tolist()

    def label(self, p: float) -> str:
        return "AI-generated" if p >= self.threshold else "Real"


def iter_images(paths):
    for p in map(Path, paths):
        if p.is_dir():
            yield from sorted(q for q in p.rglob("*") if q.suffix.lower() in EXTS)
        elif p.suffix.lower() in EXTS:
            yield p


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("paths", nargs="+")
    a = ap.parse_args(argv)
    pred = Predictor(a.checkpoint)
    for path in iter_images(a.paths):
        with Image.open(path) as im:
            p = pred.prob_ai(im)
        print(f"{pred.label(p):<13} {p * 100:5.1f}% AI   {path}")


if __name__ == "__main__":
    main()
