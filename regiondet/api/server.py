"""FastAPI server.

  GET  /health          -> {"status": "ok", "model_loaded": true}
  POST /predict         form field `file` (an image) -> score, edited flag, area, and
                        base64 PNGs of the heatmap overlay and the mask

Privacy: the photo is processed in memory and never written to disk or logged.
Run: uvicorn regiondet.api.server:app --host 127.0.0.1 --port 8000
     (set REGIONDET_CHECKPOINT to choose the checkpoint, default checkpoints/best.pt)
"""
from __future__ import annotations

import base64
import io
import os

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, ImageOps

from ..infer.predict import Predictor, overlay

app = FastAPI(title="regiondet", version="0.1.0")
_predictor: Predictor | None = None
MAX_BYTES = 15 * 1024 * 1024


def get_predictor() -> Predictor:
    global _predictor
    if _predictor is None:
        ck = os.environ.get("REGIONDET_CHECKPOINT", "checkpoints/best.pt")
        _predictor = Predictor(ck, threshold=float(os.environ.get("REGIONDET_THRESHOLD", 0.5)))
    return _predictor


def set_predictor(p: Predictor) -> None:
    global _predictor
    _predictor = p


def _png_b64(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


@app.get("/health")
def health():
    try:
        get_predictor()
        return {"status": "ok", "model_loaded": True}
    except Exception as e:  # pragma: no cover
        return {"status": "error", "model_loaded": False, "detail": str(e)}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "image larger than 15 MB")
    try:
        rgb = np.array(ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB"))
    except Exception:
        raise HTTPException(400, "not a readable image")
    finally:
        del data
    r = get_predictor()(rgb)
    return {
        "edited_probability": round(r["edited_probability"], 4),
        "edited": bool(r["edited"]),
        "edited_area_fraction": round(r["edited_area_fraction"], 4),
        "heatmap_png_base64": _png_b64(overlay(rgb, r["heatmap"])),
        "mask_png_base64": _png_b64(r["mask"] * 255),
        "model": "regiondet hybrid v0.1",
    }
