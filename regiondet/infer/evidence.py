"""The explanation shown under a result: file labels, measurements, graphs and plain-language reasons.

Two kinds of evidence, kept apart on purpose:
  * what decided the score: the trained models (their heatmap, or their score for each crop) and any AI label
    written in the file;
  * background measurements (grain, sharpness, compression, frequencies). They help a person judge the result
    but never change the score.

`photo_reference.json` holds the usual range of each measurement in untouched photos. Rebuild it with
  python -m regiondet.infer.evidence --manifest data/dataset/manifest.jsonl
"""
from __future__ import annotations

import io
import json
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

REFERENCE = Path(__file__).with_name("photo_reference.json")
SIDE = 1024      # measurements are made on a copy no larger than this
BINS = 48        # points on the frequency graph

MEASURES = {
    "grain": ("Fine grain", "Noise left in the smoothest parts. Very smooth pictures have been cleaned up or generated."),
    "grain_spread": ("Grain variation", "How much the noise changes across the picture."),
    "flat_share": ("Smooth area", "Share of the picture with almost no texture."),
    "high_freq": ("Finest detail", "Energy in the smallest details, compared with the large shapes."),
    "saturation": ("Colour strength", "Average colour intensity."),
}

# --- what the file says about itself -------------------------------------------------------------------------

SOURCE_TYPES = re.compile(rb"compositeWithTrainedAlgorithmicMedia|trainedAlgorithmicMedia")
TOOLS = [("ChatGPT", rb"ChatGPT|gpt-image"), ("OpenAI", rb"OpenAI"), ("Adobe Firefly", rb"Adobe[ _]Firefly"),
         ("Google AI", rb"Made with Google AI|Google Generative AI|Gemini"), ("Midjourney", rb"Midjourney"),
         ("Stable Diffusion", rb"Stable Diffusion|stable-diffusion"), ("ComfyUI", rb"ComfyUI")]


NO_INFO = {"format": None, "width": 0, "height": 0, "bytes": 0, "camera": None, "software": None, "taken": None,
           "has_location": False, "jpeg_quality": None, "content_credentials": False, "ai_label": False,
           "ai_tool": None, "ai_label_kind": None}


def _clean(v, limit: int = 80) -> str | None:
    s = "".join(ch for ch in str(v) if ch.isprintable()).strip()
    return s[:limit] or None


def read_file_info(data: bytes) -> dict:
    """Facts stored in the file. Labels can be removed or faked, and their signature is not checked here."""
    im = Image.open(io.BytesIO(data))
    exif = im.getexif()
    sub = exif.get_ifd(0x8769)
    text = {str(k): v for k, v in im.info.items() if isinstance(v, str)}
    found = {m.decode() for m in SOURCE_TYPES.findall(data)}
    prompt_text = "parameters" in text and "Steps:" in text["parameters"]
    comfy = "workflow" in text and "prompt" in text and '"class_type"' in text["prompt"]
    ai = bool(found) or prompt_text or comfy
    tool = None
    if ai:
        tool = "Stable Diffusion" if prompt_text else "ComfyUI" if comfy else \
            next((name for name, pat in TOOLS if re.search(pat, data)), None)
    camera = " ".join(str(v).strip("\x00 ") for v in (exif.get(271), exif.get(272)) if v)
    quality = None
    if im.format == "JPEG" and getattr(im, "quantization", None):
        # quality estimated from the average of the brightness table (standard JPEG tables)
        mean = float(np.mean(im.quantization[0]))
        scale = mean / 57.6 * 100
        quality = int(np.clip(round((200 - scale) / 2 if scale <= 100 else 5000 / scale), 1, 100))
    return {
        "format": im.format, "width": im.width, "height": im.height, "bytes": len(data),
        "camera": _clean(camera), "software": _clean(exif.get(305) or text.get("Software") or ""),
        "taken": _clean(sub.get(36867) or ""), "has_location": bool(exif.get_ifd(0x8825)),
        "jpeg_quality": quality, "content_credentials": b"c2pa" in data and b"jumb" in data,
        "ai_label": ai, "ai_tool": tool,
        "ai_label_kind": "partly" if any("composite" in f for f in found) and len(found) == 1 else "made" if ai else None,
    }


# --- measurements --------------------------------------------------------------------------------------------

def _small(rgb: np.ndarray) -> np.ndarray:
    k = SIDE / max(rgb.shape[:2])
    return rgb if k >= 1 else cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)


def _maps(rgb: np.ndarray) -> dict:
    """Per-pixel grain, sharpness and re-compression error, all in 0-255 brightness steps."""
    g8 = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    g = g8.astype(np.float32)
    again = cv2.imdecode(cv2.imencode(".jpg", g8, [cv2.IMWRITE_JPEG_QUALITY, 88])[1], cv2.IMREAD_GRAYSCALE)
    return {"grain": np.abs(g - cv2.GaussianBlur(g, (0, 0), 1.0)),
            "sharpness": np.abs(cv2.Laplacian(g, cv2.CV_32F)),
            "compression": np.abs(g - again.astype(np.float32))}


def spectrum(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(2D log spectrum, radial curve: log10 power from the coarsest to the finest detail, starting near 0)."""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    n = min(512, *g.shape)
    y, x = (g.shape[0] - n) // 2, (g.shape[1] - n) // 2
    g = g[y:y + n, x:x + n]
    win = np.hanning(n)[:, None] * np.hanning(n)[None]
    power = np.abs(np.fft.fftshift(np.fft.fft2((g - g.mean()) * win))) ** 2
    yy, xx = np.indices(power.shape) - n // 2
    r = np.hypot(yy, xx) / (n / 2)
    idx = np.minimum((r * BINS).astype(int), BINS)
    total = np.bincount(idx.ravel(), power.ravel(), BINS + 1)[:BINS]
    count = np.maximum(1, np.bincount(idx.ravel(), minlength=BINS + 1)[:BINS])
    curve = np.log10(total / count + 1e-3)
    return np.log10(power + 1e-3), curve - curve[1:4].mean()


def measure(rgb: np.ndarray, curve: np.ndarray) -> dict:
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    res = g - cv2.GaussianBlur(g, (0, 0), 1.0)
    b = 16
    h, w = (max(1, s // b) for s in g.shape)
    if min(g.shape) < b:
        blocks = np.array([res.std()])
    else:
        blocks = res[:h * b, :w * b].reshape(h, b, w, b).std(axis=(1, 3)).ravel()
    lo, hi = np.percentile(blocks, [10, 90])
    return {"grain": float(lo), "grain_spread": float(np.log10((hi + .05) / (lo + .05))),
            "flat_share": float((blocks < 1).mean()), "high_freq": float(curve[-BINS // 3:].mean()),
            "saturation": float(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1].mean() / 255)}


def compare_areas(rgb: np.ndarray, mask: np.ndarray, regions: list[dict]) -> list[dict]:
    """Each flagged area against the unflagged band just around it (nearby content is the fairest comparison)."""
    small = _small(rgb)
    h, w = small.shape[:2]
    m = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    maps, out = _maps(small), []
    for r in regions:
        x0, y0 = int(r["x"] * w), int(r["y"] * h)
        x1, y1 = int(np.ceil((r["x"] + r["width"]) * w)), int(np.ceil((r["y"] + r["height"]) * h))
        area = np.zeros_like(m)
        area[y0:y1, x0:x1] = m[y0:y1, x0:x1]
        k = 2 * max(8, round(0.5 * min(x1 - x0, y1 - y0))) + 1
        grow = lambda n: cv2.dilate(area.astype(np.uint8), np.ones((n, n), np.uint8)) > 0
        around = grow(k) & ~grow(5) & ~m  # leave out the seam itself
        if area.sum() < 20 or around.sum() < 20:
            out.append(None)
            continue
        out.append({k: {"area": float(v[area].mean()), "around": float(v[around].mean())} for k, v in maps.items()})
    return out


def map_picture(rgb: np.ndarray, name: str) -> np.ndarray:
    v = cv2.GaussianBlur(_maps(_small(rgb))[name], (0, 0), 5)
    v = np.clip(v / (np.percentile(v, 99) + 1e-6), 0, 1)
    stops = [0, .5, 1]
    return np.dstack([np.interp(v, stops, c) for c in ((245, 96, 16), (248, 146, 40), (252, 226, 92))]).astype(np.uint8)


def spectrum_picture(spec: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(spec, [5, 99.8])
    v = (np.clip((spec - lo) / (hi - lo + 1e-6), 0, 1) * 255).astype(np.uint8)
    return cv2.applyColorMap(cv2.resize(v, (320, 320), interpolation=cv2.INTER_AREA), cv2.COLORMAP_MAGMA)[..., ::-1]


def reference() -> dict | None:
    return json.loads(REFERENCE.read_text()) if REFERENCE.exists() else None


def picture_evidence(rgb: np.ndarray) -> dict:
    """Measurements of the whole picture next to the usual range in untouched photos, and the frequency graph."""
    small, ref = _small(rgb), reference()
    spec, curve = spectrum(small)
    values, rows = measure(small, curve), []
    for k, (name, note) in MEASURES.items():
        row = {"key": k, "name": name, "note": note, "value": round(values[k], 4)}
        if ref:
            q = ref["measures"][k]
            row.update(low=q["p5"], middle=q["p50"], high=q["p95"],
                       usual=bool(q["p5"] <= values[k] <= q["p95"]))
        rows.append(row)
    return {"measures": rows, "curve": [round(float(v), 3) for v in curve],
            "reference_curve": ref and ref["curve"], "reference_photos": ref and ref["photos"],
            "spectrum": spectrum_picture(spec)}


# --- the same photo after everyday changes -------------------------------------------------------------------

def _jpeg(rgb, q):
    ok, buf = cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1].copy()


STRESS = {
    "jpeg50": ("Compressed", lambda a: _jpeg(a, 50)),
    "jpeg30": ("Heavily compressed", lambda a: _jpeg(a, 30)),
    "half": ("Half size", lambda a: cv2.resize(a, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)),
    "blur": ("Blurred", lambda a: cv2.GaussianBlur(a, (0, 0), 2)),
}


# --- plain-language reasons ----------------------------------------------------------------------------------

def _pct(x):
    return "under 1%" if x < .01 else "over 99%" if x > .99 else f"{x * 100:.0f}%"


def label_reason(info: dict) -> dict:
    if info["ai_label"]:
        by = f" It names {info['ai_tool']}." if info["ai_tool"] else ""
        what = "part of this picture was made with AI" if info["ai_label_kind"] == "partly" else "AI made or redrew this picture"
        return {"tone": "bad", "text": f"A label inside the file says {what}.{by} Labels can be faked, but tools rarely add them by mistake."}
    return {"tone": "neutral", "text": "The file has no AI label. That proves nothing, because sharing or a screenshot removes labels."}


def ai_reasons(p, crops, info, evidence) -> list[dict]:
    out = []
    if p is not None:
        tone, word = ("bad", "strong") if p >= .7 else ("warn", "some") if p >= .5 else ("ok", "few")
        out.append({"tone": tone, "text": f"The AI model found {word} signs of AI across the picture ({_pct(p)})."})
    if crops:
        n = sum(c >= .5 for c in crops)
        out.append({"tone": "bad" if n >= 4 else "warn" if n else "ok",
                    "text": f"{n} of the {len(crops)} parts it looked at scored 50% or more."
                            + (" The parts disagree, so be careful with this result." if max(crops) - min(crops) > .5 else "")})
    out.append(label_reason(info))
    odd = [m["name"].lower() for m in evidence["measures"] if m.get("usual") is False]
    if odd:
        out.append({"tone": "neutral", "text": "Outside the usual range for photos: " + ", ".join(odd) + ". This is background only and did not change the score."})
    if info["camera"]:
        out.append({"tone": "neutral", "text": f"The file names a camera ({info['camera']}). That can be copied, so it is weak support."})
    return out


WORDS = {"grain": ("more grain", "less grain"), "sharpness": ("more sharp detail", "less sharp detail"),
         "compression": ("a stronger compression error", "a weaker compression error")}


def edit_reasons(r, comparison, info) -> list[dict]:
    p = r["edited_probability"]
    out = [{"tone": "bad" if r["edited"] else "ok",
            "text": f"The edit model puts the chance that part of this picture was changed at {_pct(p)}."}]
    if r["edited"] and r["regions"]:
        n = len(r["regions"])
        out.append({"tone": "bad", "text": f"{n} area{'s' * (n > 1)} stood out, covering {_pct(r['edited_area_fraction'])} of the picture."})
    elif r["edited"]:
        out.append({"tone": "warn", "text": "The picture as a whole looks edited, but no single area is clear enough to box."})
    for i, c in enumerate(comparison[:3]):
        if not c:
            continue
        diffs = []
        for k, v in c.items():
            ratio = (v["area"] + .05) / (v["around"] + .05)
            if ratio >= 1.5 or ratio <= 1 / 1.5:
                diffs.append(f"{WORDS[k][ratio < 1]} ({max(ratio, 1 / ratio):.1f}x)")
        if diffs:
            out.append({"tone": "neutral", "text": f"Area {i + 1} has {', '.join(diffs)} than the part around it. Different content can also cause this."})
    out.append(label_reason(info))
    if not r["edited"]:
        out.append({"tone": "neutral", "text": "Edits made with ChatGPT are often missed, because it redraws the whole picture."})
    return out


def build_reference(manifest: Path, n: int = 300) -> dict:
    from concurrent.futures import ThreadPoolExecutor

    rows = [json.loads(line) for line in open(manifest, encoding="utf8")]
    clean = [r for r in rows if r["label"] == 0 and r["kind"] == "photo" and r["split"] == "train"]
    clean = clean[::max(1, len(clean) // n)][:n]

    def one(r):
        rgb = _small(np.array(Image.open(manifest.parent / r["image"]).convert("RGB")))
        curve = spectrum(rgb)[1]
        return measure(rgb, curve), curve

    with ThreadPoolExecutor(4) as ex:
        res = list(ex.map(one, clean))
    curves = np.array([c for _, c in res])
    q = lambda a: [np.round(v, 4) for v in np.percentile(a, [5, 50, 95], axis=0)]
    return {"photos": len(res),
            "measures": {k: dict(zip(("p5", "p50", "p95"), map(float, q([m[k] for m, _ in res])))) for k in MEASURES},
            "curve": dict(zip(("p5", "p50", "p95"), (v.tolist() for v in q(curves))))}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Measure untouched photos for the explanation graphs")
    ap.add_argument("--manifest", type=Path, required=True)
    ref = build_reference(ap.parse_args().manifest)
    REFERENCE.write_text(json.dumps(ref))
    print(ref["photos"], "photos", ref["measures"])
