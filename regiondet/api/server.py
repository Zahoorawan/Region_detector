"""FastAPI server.

  GET  /                the web interface (app/static/index.html)
  GET  /health          -> {"status": "ok", "model_loaded": true}
  POST /predict         form field `file` (an image), optional `kind` = photo | idcard -> both checks: the edited
                        score, area and boxes, the whole-image AI score, one verdict, and base64 PNGs of the
                        heatmap overlay, the see-through heat layer and the mask

Privacy: the photo is processed in memory and never written to disk or logged.
Run: uvicorn regiondet.api.server:app --host 127.0.0.1 --port 8000
     (set REGIONDET_CHECKPOINT to choose the checkpoint, default: utils/config.py default_checkpoint;
     REGIONDET_WHOLE_IMAGE=0 turns the whole-image AI check off)
"""
from __future__ import annotations

import base64
import io
import os
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

from ..infer.combined import CombinedDetector, WholeImageCheck
from ..infer.predict import Predictor, overlay
from ..utils.config import default_checkpoint

app = FastAPI(title="regiondet", version="0.2.0")
STATIC = Path(__file__).resolve().parents[1] / "app" / "static"
app.mount("/static", StaticFiles(directory=STATIC), name="static")
_predictor: CombinedDetector | None = None
MAX_BYTES = 15 * 1024 * 1024


def get_predictor() -> CombinedDetector:
    global _predictor
    if _predictor is None:
        ck = os.environ.get("REGIONDET_CHECKPOINT") or default_checkpoint()
        region = Predictor(ck, threshold=float(os.environ.get("REGIONDET_THRESHOLD", 0.5)))
        whole = None if os.environ.get("REGIONDET_WHOLE_IMAGE", "1") == "0" else WholeImageCheck()
        _predictor = CombinedDetector(region, whole)
    return _predictor


def set_predictor(p, whole_image=None) -> None:
    """Use these models instead of the defaults (for the command line and the tests)."""
    global _predictor
    _predictor = CombinedDetector(p, whole_image)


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


def heat_layer(heat: np.ndarray, max_side: int = 1400) -> np.ndarray:
    """RGBA picture to lay over the photo: clear where nothing was found, then yellow to red."""
    k = min(1.0, max_side / max(heat.shape))
    if k < 1:
        heat = cv2.resize(heat, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    t = np.clip(heat, 0, 1)
    stops = [0.0, 0.5, 0.75, 1.0]
    rgb = [np.interp(t, stops, c) for c in ((255, 255, 250, 206), (214, 190, 104, 22), (64, 20, 18, 38))]
    alpha = np.interp(t, [0.0, 0.15, 0.5, 1.0], [0, 0, 190, 235])
    return np.dstack([*rgb, alpha]).round().astype(np.uint8)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})


@app.post("/predict")
async def predict(file: UploadFile = File(...), kind: Literal["photo", "idcard"] = Form("photo")):
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "image larger than 15 MB")
    try:
        rgb = np.array(ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB"))
    except Exception:
        raise HTTPException(400, "not a readable image")
    finally:
        del data
    return await run_in_threadpool(_answer, rgb, kind)


def _answer(rgb: np.ndarray, kind: str) -> dict:
    r = get_predictor()(rgb, kind)
    p = r["ai_probability"]
    return {
        "verdict": r["verdict"],
        "headline": r["headline"],
        "explanation": r["explanation"],
        "edited_probability": round(r["edited_probability"], 4),
        "edited": bool(r["edited"]),
        "edited_area_fraction": round(r["edited_area_fraction"], 4),
        "regions": [{k: round(v, 4) for k, v in b.items()} for b in r["regions"]],
        "ai_probability": None if p is None else round(p, 4),
        "ai_generated": r["ai_generated"],
        "ai_status": r["ai_status"],
        "width": rgb.shape[1],
        "height": rgb.shape[0],
        "heatmap_png_base64": _png_b64(overlay(rgb, r["heatmap"])),
        "heat_layer_png_base64": _png_b64(heat_layer(r["heatmap"])),
        "mask_png_base64": _png_b64(r["mask"] * 255),
        "model": "regiondet hybrid v0.1 + AI Image Detector v2",
    }
