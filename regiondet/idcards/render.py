"""Draw a mock ID card with Pillow.

Cards are drawn in two layers so a fraud edit can happen in between:
  render_base()   background, header, photo, labels and values  (edits happen on this layer)
  add_specimen()  the SPECIMEN marks, always drawn last on every card, edited or not
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from ..utils.fonts import font_from, get_font, prepare_rtl, urdu_supported
from .templates import LABELS, Template

CARD_W, CARD_H = 1012, 638  # ID-1 card shape (85.6 x 54 mm)


@dataclass
class TextStyle:
    size_scale: float = 1.0
    dx: int = 0
    dy: int = 0
    color_shift: int = 0
    bold: bool = True
    font: str | None = None         # font file for Latin text; None = the default bold/regular font


def _pattern(d: ImageDraw.ImageDraw, t: Template, w: int, h: int, seed: int):
    rng = random.Random(seed)
    col = tuple(max(0, c - 18) for c in t.bg)
    if t.pattern == "waves":
        for k in range(0, h, 14):
            pts = [(x, k + 5 * math.sin(x / 37 + k + rng.random())) for x in range(0, w + 8, 8)]
            d.line(pts, fill=col, width=1)
    elif t.pattern == "dots":
        for y in range(0, h, 12):
            for x in range((y // 12) % 2 * 6, w, 12):
                d.ellipse([x, y, x + 2, y + 2], fill=col)
    elif t.pattern == "lines":
        for k in range(-h, w, 16):
            d.line([(k, 0), (k + h, h)], fill=col, width=1)
    else:
        for x in range(0, w, 20):
            d.line([(x, 0), (x, h)], fill=col)
        for y in range(0, h, 20):
            d.line([(0, y), (w, y)], fill=col)
    # an invented round "seal" made of rings, not any real emblem
    cx, cy, r = int(w * 0.86), int(h * 0.80), int(h * 0.13)
    for i in range(5):
        d.ellipse([cx - r + i * 6, cy - r + i * 6, cx + r - i * 6, cy + r - i * 6], outline=t.accent, width=2)


def _px(box, w, h):
    x0, y0, x1, y1 = box
    return int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)


def draw_value(d: ImageDraw.ImageDraw, t: Template, field: str, value: str, box_px, style: TextStyle):
    """Draw one field's label and value. Returns the value's pixel box (y0, x0, y1, x1)."""
    x0, y0, x1, y1 = box_px
    bh = y1 - y0
    label = LABELS.get(field, "")
    lab_w = 0
    if label:
        lf = get_font(max(10, int(bh * 0.42)), "regular")
        d.text((x0, y0 + int(bh * 0.30)), label + ":", fill=tuple(min(255, c + 70) for c in t.text), font=lf)
        lab_w = int(d.textlength(label + ": ", font=lf)) + 6
    col = tuple(int(np.clip(c + style.color_shift, 0, 255)) for c in t.text)
    if field == "name_ur":
        if not urdu_supported():
            return None
        font = get_font(max(12, int(bh * 0.70 * style.size_scale)), "urdu")
        text, kw = prepare_rtl(value)
        tw = int(d.textlength(text, font=font, **kw))
        pos = (x1 - tw - 4 + style.dx, y0 + style.dy)
        d.text(pos, text, fill=col, font=font, **kw)
        bb = d.textbbox(pos, text, font=font, **kw)
    else:
        size = max(12, int(bh * 0.62 * style.size_scale))
        font = font_from(style.font, size) if style.font else get_font(size, "bold" if style.bold else "regular")
        pos = (x0 + lab_w + style.dx, y0 + int(bh * 0.12) + style.dy)
        d.text(pos, value, fill=col, font=font)
        bb = d.textbbox(pos, value, font=font)
    pad = 4
    return (max(0, bb[1] - pad), max(0, bb[0] - pad), bb[3] + pad, bb[2] + pad)


@dataclass
class CardLayers:
    base: np.ndarray                 # card without SPECIMEN marks
    value_boxes: dict                # field -> (y0, x0, y1, x1) in pixels
    photo_box: tuple                 # (y0, x0, y1, x1)
    template: Template
    fields: dict
    seed: int


def render_base(t: Template, fields: dict, face: np.ndarray, seed: int,
                styles: dict | None = None, w: int = CARD_W, h: int = CARD_H) -> CardLayers:
    styles = styles or {}
    im = Image.new("RGB", (w, h), t.bg)
    d = ImageDraw.Draw(im)
    _pattern(d, t, w, h, seed)
    d.rectangle([0, 0, w, int(h * 0.19)], fill=t.band)
    d.text((int(w * 0.04), int(h * 0.025)), t.issuer, fill=(255, 255, 255), font=get_font(int(h * 0.05), "bold"))
    d.text((int(w * 0.04), int(h * 0.105)), t.title, fill=t.accent, font=get_font(int(h * 0.045), "regular"))
    px0, py0, px1, py1 = _px(t.photo_box, w, h)
    face_img = Image.fromarray(face).resize((px1 - px0, py1 - py0))
    im.paste(face_img, (px0, py0))
    d.rectangle([px0 - 2, py0 - 2, px1 + 1, py1 + 1], outline=t.accent, width=3)
    boxes = {}
    for f, box in t.fields.items():
        if f not in fields:
            continue
        vb = draw_value(d, t, f, fields[f], _px(box, w, h), styles.get(f, TextStyle()))
        if vb is not None:
            boxes[f] = vb
    return CardLayers(np.array(im), boxes, (py0, px0, py1, px1), t, dict(fields), seed)


def redraw_field(layers: CardLayers, field: str, new_value: str, style: TextStyle):
    """Render the same card again with one field changed (same background, same seed), so a
    fraud edit can copy just that box back - the way a careful forger would.
    Returns (image, pixel box of the new value)."""
    t = layers.template
    im = Image.fromarray(layers.base.copy())
    d = ImageDraw.Draw(im)
    w, h = im.size
    # repaint the field area from a fresh background of the same card
    clean = Image.new("RGB", (w, h), t.bg)
    cd = ImageDraw.Draw(clean)
    _pattern(cd, t, w, h, layers.seed)
    x0, y0, x1, y1 = _px(t.fields[field], w, h)
    y0b, x0b, y1b, x1b = layers.value_boxes.get(field, (y0, x0, y1, x1))
    region = (min(x0, x0b), min(y0, y0b), max(x1, x1b), max(y1, y1b))
    im.paste(clean.crop(region), region[:2])
    new_box = draw_value(d, t, field, new_value, (x0, y0, x1, y1), style)
    return np.array(im), new_box


def add_specimen(card: np.ndarray, rng: random.Random) -> np.ndarray:
    """Draw the SPECIMEN marks. Called for every card; there is deliberately no option to skip it."""
    h, w = card.shape[:2]
    base = Image.fromarray(card).convert("RGBA")
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    font = get_font(int(h * 0.22), "bold")
    text = "SPECIMEN"
    tw = d.textlength(text, font=font)
    d.text(((w - tw) / 2, h * 0.36), text, font=font, fill=(200, 30, 30, rng.randint(70, 110)))
    layer = layer.rotate(rng.uniform(14, 24), resample=Image.BICUBIC, center=(w / 2, h / 2))
    d2 = ImageDraw.Draw(layer)
    small = get_font(int(h * 0.035), "bold")
    d2.text((int(w * 0.04), int(h * 0.93)), "SPECIMEN - NOT A REAL DOCUMENT - FOR AI TRAINING ONLY",
            font=small, fill=(200, 30, 30, 230))
    return np.array(Image.alpha_composite(base, layer).convert("RGB"))
