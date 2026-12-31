"""Both checks on one photo: was the whole picture made by AI, and was one area of it edited?

  whole image  regiondet/whole_image  CLIP features + a real/AI head (from AI Image Detector v2)
  region       infer/predict.py       heatmap + "edited" score

The two answers are kept apart, because they fail in different ways, and then summed up in one
verdict. A verdict of "clean" means neither check found anything; it never proves a photo is real.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

WHOLE_IMAGE_WEIGHTS = Path(__file__).resolve().parents[1] / "whole_image" / "weights"

VERDICTS = {
    "both": ("Edited, and it looks AI-made",
             "One area does not match the rest, and the picture as a whole looks AI-generated."),
    "edited": ("Edited area found",
               "The highlighted part does not match the rest of the photo."),
    "ai_generated": ("Likely made by AI",
                     "The whole picture looks AI-generated or redrawn by AI. No single area stands out."),
    "maybe_ai": ("Possibly made by AI",
                 "The picture has some signs of AI, but the result is close. Check it another way."),
    "labelled": ("The file says AI was used",
                 "A label inside the file says so, even though the picture itself did not give it away."),
    "clean": ("Nothing found",
              "Neither check found a problem. That is not proof the photo is real."),
}


class WholeImageCheck:
    """AI Image Detector v2. Runs on the CPU by default, so a small GPU stays free for the heatmap;
    set REGIONDET_WHOLE_IMAGE_DEVICE=cuda to change that. Loads CLIP on first use."""

    def __init__(self, weights: str | Path = WHOLE_IMAGE_WEIGHTS, device: str | None = None, predictor=None):
        self.weights = weights
        self.device = device or os.environ.get("REGIONDET_WHOLE_IMAGE_DEVICE", "cpu")
        self._predictor = predictor
        self._lock = threading.Lock()

    def load(self):
        with self._lock:
            if self._predictor is None:
                from ..whole_image.predict import Predictor
                self._predictor = Predictor(str(self.weights), device=self.device)
        return self._predictor

    def __call__(self, rgb: np.ndarray) -> float:
        return self.load().prob_ai(Image.fromarray(rgb))

    def crops(self, rgb: np.ndarray) -> list[float]:
        """The five crop scores; their average is the score `__call__` gives."""
        return self.load().crop_probs(Image.fromarray(rgb))


def verdict_for(edited: bool, ai_probability: float | None, possible: float = 0.5, likely: float = 0.7,
                ai_label: bool = False) -> str:
    """`ai_probability` is None when the whole-image check did not run. `ai_label`: the file itself says AI was
    used, which counts unless the models already found something stronger."""
    if ai_label and not edited and (ai_probability is None or ai_probability < likely):
        return "labelled"
    p = -1.0 if ai_probability is None else ai_probability
    if edited:
        return "both" if p >= likely else "edited"
    return "ai_generated" if p >= likely else "maybe_ai" if p >= possible else "clean"


def flagged_regions(mask: np.ndarray, min_fraction: float = 0.0002, limit: int = 6) -> list[dict]:
    """Boxes round the flagged areas, biggest first, as fractions of the photo's width and height."""
    h, w = mask.shape
    k = max(3, round(max(h, w) * 0.012)) | 1
    joined = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
    out = []
    for i in range(1, n):
        x, y, bw, bh = (int(v) for v in stats[i][:4])
        area = float(((labels[y:y + bh, x:x + bw] == i) & (mask[y:y + bh, x:x + bw] > 0)).sum()) / (h * w)
        if area >= min_fraction:
            out.append({"x": x / w, "y": y / h, "width": bw / w, "height": bh / h, "area_fraction": area})
    out.sort(key=lambda r: -r["area_fraction"])
    # specks next to a much bigger area are noise; the heatmap still shows them
    return [r for r in out if r["area_fraction"] >= 0.1 * out[0]["area_fraction"]][:limit]


class CombinedDetector:
    def __init__(self, region, whole_image: WholeImageCheck | None = None):
        self.region, self.whole_image = region, whole_image
        self._lock = threading.Lock()

    def __call__(self, rgb: np.ndarray, kind: str = "photo", check: str = "both", ai_label: bool = False) -> dict:
        """check: "both", "edit" (region model only) or "ai" (whole-image model only)."""
        with self._lock:  # one photo at a time: the models share one small GPU
            r = dict(self.region(rgb, kind)) if check != "ai" else {"edited": False}
            p, crops, status = None, None, "off"
            if self.whole_image is not None and check != "edit":
                if kind == "idcard":
                    # Cards are printed graphics, not camera scenes, and v2 was never trained on them:
                    # it called 13 of 14 untouched mock cards AI-made (Dec 31, 2026).
                    status = "skipped_idcard"
                else:
                    try:
                        crops = self.whole_image.crops(rgb)
                        p, status = sum(crops) / len(crops), "ok"
                    except Exception as e:  # e.g. CLIP not downloaded yet and no internet
                        status = "unavailable"
                        r["ai_error"] = f"{type(e).__name__}: {e}"
        code = verdict_for(r["edited"], p, ai_label=ai_label)
        headline, explanation = VERDICTS[code]
        if code == "clean" and check == "ai":
            if status == "ok":
                headline, explanation = "No strong signs of AI", "The picture looks like a normal photo to the AI check. That is not proof it is real."
            else:
                headline, explanation = "The AI check could not run", "No score was made for this picture."
        elif code == "ai_generated" and check == "ai":
            explanation = "The whole picture looks AI-generated or redrawn by AI."
        elif code == "clean" and check == "edit":
            headline, explanation = "No edit found", "No area stands out from the rest. That is not proof the photo is untouched."
        r.update(check=check, ai_probability=p, ai_crops=crops, ai_status=status, ai_generated=None if p is None else p >= 0.5,
                 verdict=code, headline=headline, explanation=explanation,
                 regions=flagged_regions(r["mask"]) if r["edited"] else [])
        return r
