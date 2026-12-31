"""Mock cards whose edits leave the traces real edits leave (idcards.realistic: true).

The first generator repainted a field perfectly on the flat card and photographed the card afterwards.
A neat redraw was then pixel for pixel a genuine card with other text, so "edited" was a label nobody
could learn. Here an edit is made in one of two ways:

  after_photo   the photo or scan itself is edited (the usual way): the new text or face carries another
                noise, blur, resampling and JPEG history than the photo around it
  before_photo  the flat card is altered and then photographed: the traces are visible flaws (other font,
                size, position, ink, or background)

Each edit is compared with a genuine card showing the same content, photographed the same way. If the
two cannot be told apart, the edit is drawn again. Clean cards get the same fonts, colours, wear,
cameras and re-saving, so none of those means "edited". SPECIMEN marks are on every card, as before.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, replace

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ..augment.degrade import jpeg, resize_round_trip, resize_to
from ..edits.classic import draw_text_box
from ..edits.regions import feather
from ..utils.fonts import card_fonts, font_from, get_font
from .fields import alternative_value, make_fields
from .fraud import FIELD_WEIGHTS, ai_face
from .phone import place
from .render import (CARD_H, CARD_W, LABELS, CardLayers, TextStyle, _pattern, _px, add_specimen, draw_value,
                     render_base)
from .templates import TEMPLATES, Template

PARTIAL_FIELDS = ("id_number", "dob", "expiry")  # fields where often only a digit or two is changed
WEIGHTS = {"field_redraw": 5, "field_patch": 1, "face_swap": 2, "ai_face": 0.7}
TRIES = 10


# ---------------------------------------------------------------- how a genuine card looks

def _jitter(col, rng, amount, lo=0, hi=255):
    return tuple(int(np.clip(c + rng.randint(-amount, amount), lo, hi)) for c in col)


def card_look(t: Template, rng: random.Random) -> Template:
    """The same invented design with its own colours, pattern and small layout shifts."""
    dx, dy = rng.uniform(-0.008, 0.008), rng.uniform(-0.008, 0.008)
    fields = {k: (a + dx, b + dy, c + dx, d + dy) for k, (a, b, c, d) in t.fields.items()}
    return replace(t, bg=_jitter(t.bg, rng, 16, 205), band=_jitter(t.band, rng, 45, 0, 185),
                   accent=_jitter(t.accent, rng, 40), text=_jitter(t.text, rng, 22), fields=fields,
                   pattern=rng.choice(["waves", "dots", "lines", "grid"]))


def _value_xy(t: Template, field: str, style: TextStyle):
    """(font, x, y) draw_value uses for a Latin field."""
    x0, y0, _, y1 = _px(t.fields[field], CARD_W, CARD_H)
    bh = y1 - y0
    lab = LABELS.get(field, "")
    lab_w = int(get_font(max(10, int(bh * 0.42)), "regular").getlength(lab + ": ")) + 6 if lab else 0
    size = max(12, int(bh * 0.62 * style.size_scale))
    font = font_from(style.font, size) if style.font else get_font(size, "bold" if style.bold else "regular")
    return font, x0 + lab_w + style.dx, y0 + int(bh * 0.12) + style.dy


def genuine_styles(t: Template, fields: dict, rng: random.Random) -> dict:
    """One font for the whole card; sometimes the number uses a second one, as on many real cards."""
    main, scale = rng.choice(card_fonts()), rng.uniform(0.92, 1.05)
    second = rng.choice(card_fonts()) if rng.random() < 0.25 else main
    out = {}
    for f in t.fields:
        st = TextStyle(size_scale=scale, font=second if f == "id_number" else main)
        if f != "name_ur":  # long names and addresses are printed smaller instead of running off
            for _ in range(20):
                font, x, _ = _value_xy(t, f, st)
                if font.getlength(fields[f]) <= t.fields[f][2] * CARD_W - x:
                    break
                st = replace(st, size_scale=st.size_scale * 0.95)
        out[f] = st
    return out


# ---------------------------------------------------------------- edits on the flat card

@dataclass
class FlatEdit:
    card: np.ndarray      # card with the edit
    genuine: np.ndarray   # a genuine card with the same new content
    mask: np.ndarray      # edited area (a solid box)
    kind: str
    info: dict


def _box(shape, y0, x0, y1, x1):
    h, w = shape[:2]
    y0, x0, y1, x1 = max(0, int(y0)), max(0, int(x0)), min(h, int(np.ceil(y1))), min(w, int(np.ceil(x1)))
    m = np.zeros((h, w), np.float32)
    m[y0:y1, x0:x1] = 1
    return m, (y0, x0, y1, x1)


def flawed(style: TextStyle, rng: random.Random, n: int) -> tuple[TextStyle, str | None, list[str]]:
    """`n` visible mistakes -> (text style, background mistake, their names)."""
    names, ground = rng.sample(["font", "size", "shift", "ink", "ground"], n), None
    if "font" in names:
        style = replace(style, font=rng.choice([f for f in card_fonts() if f != style.font] or [style.font]))
    if "size" in names:
        style = replace(style, size_scale=style.size_scale * (1 + rng.choice([-1, 1]) * rng.uniform(0.06, 0.14)))
    if "shift" in names:
        style = replace(style, dx=rng.choice([-1, 1]) * rng.randint(2, 7), dy=rng.choice([-1, 1]) * rng.randint(3, 6))
    if "ink" in names:
        style = replace(style, color_shift=rng.randint(30, 75))
    if "ground" in names:
        ground = rng.choice(["flat", "tone", "tone"])
    return style, ground, names


def _repaint(layers: CardLayers, region, ground, rng):
    """Copy of the card with `region` returned to empty background."""
    t = layers.template
    clean = Image.new("RGB", (CARD_W, CARD_H), t.bg)
    if ground != "flat":  # "flat": the forger lost the fine pattern
        _pattern(ImageDraw.Draw(clean), t, CARD_W, CARD_H, layers.seed)
    y0, x0, y1, x1 = region
    patch = np.array(clean)[y0:y1, x0:x1].astype(np.float32)
    if ground == "tone":
        patch += rng.choice([-1, 1]) * rng.uniform(6, 16) + np.array([rng.uniform(-3, 3) for _ in range(3)])
    out = layers.base.copy()
    out[y0:y1, x0:x1] = np.clip(patch, 0, 255)
    return out


def change_field(layers: CardLayers, styles: dict, rng: random.Random, n_flaws: int) -> FlatEdit:
    fields = [f for f in FIELD_WEIGHTS if f in layers.value_boxes]
    field = rng.choices(fields, [FIELD_WEIGHTS[f] for f in fields])[0]
    old, t, own = layers.fields[field], layers.template, styles[field]
    style, ground, flaws = flawed(own, rng, n_flaws)
    if field in PARTIAL_FIELDS and rng.random() < 0.45:
        return _change_digits(layers, field, old, own, style, ground, flaws, rng)
    new = alternative_value(field, old, rng, layers.seed)
    if field in ("name", "address"):  # same print size, so it has to fit in the same place
        for k in range(12):
            if len(new) <= len(old) + 1:
                break
            new = alternative_value(field, old, rng, layers.seed + 31 * (k + 1))
    px = _px(t.fields[field], CARD_W, CARD_H)
    probe = ImageDraw.Draw(Image.new("RGB", (CARD_W, CARD_H)))
    boxes = [layers.value_boxes[field], draw_value(probe, t, field, new, px, style), draw_value(probe, t, field, new, px, own)]
    mask, region = _box(layers.base.shape, min(b[0] for b in boxes), min(b[1] for b in boxes),
                        max(b[2] for b in boxes), max(b[3] for b in boxes))

    def with_text(st, gr):
        im = Image.fromarray(_repaint(layers, region, gr, rng))
        draw_value(ImageDraw.Draw(im), t, field, new, px, st)
        out, (y0, x0, y1, x1) = layers.base.copy(), region
        out[y0:y1, x0:x1] = np.array(im)[y0:y1, x0:x1]
        return out

    return FlatEdit(with_text(style, ground), with_text(own, None), mask, "field_redraw",
                    {"field": field, "old": old, "new": new, "part": "whole", "flaws": flaws})


def _change_digits(layers, field, old, own, style, ground, flaws, rng) -> FlatEdit:
    """Only one to three neighbouring digits are changed, for example the birth year."""
    starts = [i for i, c in enumerate(old) if c.isdigit()]
    i = rng.choice(starts)
    j = i + 1
    while j < len(old) and old[j].isdigit() and j - i < 3 and rng.random() < 0.5:
        j += 1
    digits = old[i:j]
    while digits == old[i:j]:
        digits = "".join(rng.choice("0123456789") for _ in range(j - i))
    font, x, y = _value_xy(layers.template, field, own)
    a, b = x + font.getlength(old[:i]), x + font.getlength(old[:j])
    vy0, _, vy1, _ = layers.value_boxes[field]
    mask, region = _box(layers.base.shape, vy0 - 2, a - 1, vy1 + 2, b + 1)

    def with_text(st, gr):
        f, x2, y2 = _value_xy(layers.template, field, st)
        im = Image.fromarray(_repaint(layers, region, gr, rng))
        col = tuple(int(np.clip(c + st.color_shift, 0, 255)) for c in layers.template.text)
        ImageDraw.Draw(im).text((a + (x2 - x) / 2, y2), digits, fill=col, font=f)
        out, (y0, x0, y1, x1) = layers.base.copy(), region
        out[y0:y1, x0:x1] = np.array(im)[y0:y1, x0:x1]
        return out

    return FlatEdit(with_text(style, ground), with_text(own, None), mask, "field_redraw",
                    {"field": field, "old": old, "new": old[:i] + digits + old[j:], "part": "digits", "flaws": flaws})


def patch_field(layers: CardLayers, rng: random.Random) -> FlatEdit:
    """A crude edit: flat colour box and new text."""
    fields = [f for f in FIELD_WEIGHTS if f in layers.value_boxes and f != "name_ur"]
    field = rng.choices(fields, [FIELD_WEIGHTS[f] for f in fields])[0]
    new = alternative_value(field, layers.fields[field], rng, layers.seed)
    mask, region = _box(layers.base.shape, *layers.value_boxes[field])
    out, _ = draw_text_box(layers.base, region, new, rng, fg=tuple(int(c) for c in layers.template.text),
                           font_kind=rng.choice(["bold", "regular"]))
    out = np.where(mask[..., None] > 0, out, layers.base)  # long text is cut off at the box
    return FlatEdit(out, layers.base, mask, "field_patch", {"field": field, "old": layers.fields[field], "new": new})


def swap_face(layers: CardLayers, rng: random.Random, faces, flaw: bool) -> FlatEdit:
    y0, x0, y1, x1 = layers.photo_box
    h, w = y1 - y0, x1 - x0
    face, info = faces.get(h, w, rng)
    good = layers.base.copy()
    good[y0:y1, x0:x1] = face
    bad, box, flaws = good.copy(), (y0, x0, y1, x1), []
    if flaw:
        flaws = [rng.choice(["edge", "soft", "colour"])]
        if flaws == ["edge"]:  # a new photo that does not sit exactly in the old frame
            p = [rng.randint(-7, 7) for _ in range(4)]
            box = (y0 + p[0], x0 + p[1], y1 + p[2], x1 + p[3])
            bad = layers.base.copy()
            bad[box[0]:box[2], box[1]:box[3]] = cv2.resize(face, (box[3] - box[1], box[2] - box[0]))
        elif flaws == ["soft"]:
            bad[y0:y1, x0:x1] = resize_round_trip(face, rng.uniform(0.15, 0.35))
        else:
            bad[y0:y1, x0:x1] = np.clip(face * np.array([rng.uniform(0.8, 1.2) for _ in range(3)]) + rng.uniform(-20, 20), 0, 255)
    mask, _ = _box(layers.base.shape, *box)
    return FlatEdit(bad, good, mask, "face_swap", {**info, "flaws": flaws})


# ---------------------------------------------------------------- photographing the card

def wear(card: np.ndarray, rng: random.Random) -> np.ndarray:
    """Scratches, a fold and stains, on clean and edited cards alike."""
    h, w = card.shape[:2]
    img = card.astype(np.float32)
    if rng.random() < 0.35:
        layer = np.zeros((h, w), np.float32)
        for _ in range(rng.randint(1, 6)):
            p, a = (rng.randrange(w), rng.randrange(h)), rng.uniform(0, 6.28)
            n = rng.randint(30, 300)
            cv2.line(layer, p, (int(p[0] + n * np.cos(a)), int(p[1] + n * np.sin(a))), rng.choice([-1.0, 1.0]), 1, cv2.LINE_AA)
        img += layer[..., None] * rng.uniform(20, 60)
    if rng.random() < 0.12:
        x, d = rng.randrange(w // 5, 4 * w // 5), np.arange(w, dtype=np.float32)
        img += (np.exp(-((d - x) / 2.0) ** 2) * 35 - np.exp(-((d - x - 4) / 3.0) ** 2) * 30)[None, :, None]
    if rng.random() < 0.2:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r = rng.uniform(15, 80)
        blot = np.exp(-(((yy - rng.randrange(h)) ** 2 + (xx - rng.randrange(w)) ** 2) / (2 * r * r)))
        img -= blot[..., None] * np.array([rng.uniform(5, 25), rng.uniform(8, 30), rng.uniform(15, 45)])
    return np.clip(img, 0, 255).astype(np.uint8)


def scan(card: np.ndarray, mask: np.ndarray, rng: random.Random):
    """A flat scan: slightly turned, on the white scanner lid."""
    h, w = card.shape[:2]
    pad = rng.randint(0, 40)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-1.5, 1.5), rng.uniform(0.95, 1.0))
    M[:, 2] += pad
    size, lid = (w + 2 * pad, h + 2 * pad), rng.randint(235, 255)
    img = cv2.warpAffine(card, M, size, flags=cv2.INTER_LINEAR, borderValue=(lid, lid, lid))
    m = cv2.warpAffine(mask.astype(np.float32), M, size, flags=cv2.INTER_LINEAR)
    img = np.clip(img.astype(np.float32) * rng.uniform(0.92, 1.04), 0, 255).astype(np.uint8)
    return img, (m > 0.5).astype(np.float32)


def camera_settings(rng: random.Random, flat: bool) -> dict:
    return {"blur": rng.uniform(0.3, 0.7) if flat else rng.uniform(0.4, 1.3), "move": 0 if flat or rng.random() < 0.8 else rng.choice([3, 5]),
            "noise": rng.uniform(0.8, 3.0) if flat else rng.uniform(1.5, 6.0), "grain": rng.uniform(0.0, 0.8),
            "sharpen": rng.uniform(0.3, 1.0) if rng.random() < 0.35 else 0.0, "quality": rng.randint(72, 96),
            "seed": rng.randrange(2**31)}


def camera(img: np.ndarray, c: dict) -> np.ndarray:
    out = cv2.GaussianBlur(img, (0, 0), c["blur"]).astype(np.float32) if c["blur"] > 0.05 else img.astype(np.float32)
    if c["move"]:
        k = np.zeros((c["move"], c["move"]), np.float32)
        k[c["move"] // 2] = 1 / c["move"]
        out = cv2.filter2D(out, -1, k)
    noise = np.random.default_rng(c["seed"]).normal(0, 1, img.shape).astype(np.float32)
    if c["grain"] > 0.2:  # neighbouring pixels share noise, as after a phone's own processing
        noise = cv2.GaussianBlur(noise, (0, 0), c["grain"])
        noise /= noise.std() + 1e-6
    out += noise * c["noise"]
    if c["sharpen"]:
        out += c["sharpen"] * (out - cv2.GaussianBlur(out, (0, 0), 1.2))
    out = np.clip(out, 0, 255).astype(np.uint8)
    return jpeg(out, c["quality"]) if c["quality"] else out


def sending_settings(rng: random.Random) -> dict:
    """What happens to the finished file, edited or not: tone changes, resizing, saving again."""
    return {"scale": rng.uniform(0.7, 0.98) if rng.random() < 0.3 else 1.0,
            "gain": rng.uniform(0.92, 1.08) if rng.random() < 0.3 else 1.0,
            "quality": [rng.randint(78, 97)] + ([rng.randint(72, 92)] if rng.random() < 0.25 else [])}


def send(img: np.ndarray, mask: np.ndarray, s: dict):
    if s["scale"] != 1.0:
        img, mask = resize_to(img, mask, s["scale"])
    if s["gain"] != 1.0:
        img = np.clip(img.astype(np.float32) * s["gain"], 0, 255).astype(np.uint8)
    for q in s["quality"]:
        img = jpeg(img, q)
    return img, mask


def paste_into_photo(photo: np.ndarray, scene: np.ndarray, mask: np.ndarray, cam: dict, rng: random.Random):
    """Edit the finished photo: the new area comes from `scene` but with its own history."""
    how = rng.choice(["clean", "clean", "other_photo", "resampled"])
    if how == "clean":  # typed or pasted straight in: hardly any noise, sharper than the photo
        c = {**cam, "blur": rng.uniform(0, 0.6), "move": 0, "noise": rng.uniform(0, 0.35) * cam["noise"], "sharpen": 0, "quality": 0}
    elif how == "other_photo":
        c = camera_settings(rng, rng.random() < 0.3)
    else:
        scene = resize_round_trip(scene, rng.uniform(0.45, 0.8))
        c = {**cam, "noise": rng.uniform(0.3, 1.0) * cam["noise"], "quality": 0}
    patch = camera(scene, {**c, "seed": rng.randrange(2**31)}).astype(np.float32)
    if rng.random() < 0.4:
        patch += rng.uniform(-7, 7)
    if rng.random() < 0.5:  # not turned exactly like the card
        ys, xs = np.where(mask > 0.5)
        M = cv2.getRotationMatrix2D((float(xs.mean()), float(ys.mean())), rng.uniform(-1.2, 1.2), 1.0)
        M[:, 2] += [rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5)]
        size = (mask.shape[1], mask.shape[0])
        patch = cv2.warpAffine(patch, M, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        mask = (cv2.warpAffine(mask, M, size, flags=cv2.INTER_LINEAR) > 0.5).astype(np.float32)
    a = (feather(mask, rng.choice([0, 1, 1, 2])) * mask)[..., None]
    return np.clip(photo * (1 - a) + np.clip(patch, 0, 255) * a + 0.5, 0, 255).astype(np.uint8), mask, how


def trace(img: np.ndarray, genuine: np.ndarray, mask: np.ndarray) -> dict:
    """How far the edited area is from the same area of a genuine photo with the same content:
    `texture` = noise and sharpness (log ratio), `look` = visible difference (grey levels)."""
    ys, xs = np.where(mask > 0.5)
    if len(ys) < 30:
        return {"texture": 0.0, "look": 0.0}
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    a, b = (cv2.cvtColor(i[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY).astype(np.float32) for i in (img, genuine))
    la, lb = cv2.GaussianBlur(a, (0, 0), 1.5), cv2.GaussianBlur(b, (0, 0), 1.5)
    ha, hb = np.median(np.abs(a - la)), np.median(np.abs(b - lb))
    return {"texture": round(float(np.log((ha + 0.3) / (hb + 0.3))), 3), "look": round(float(np.abs(la - lb).mean()), 2)}


def is_visible(t: dict) -> bool:
    return abs(t["texture"]) >= 0.25 or t["look"] >= 3.0


def make_realistic_card(i: int, cfg: dict, faces, ai_edit=None, backgrounds=None, clean: bool | None = None):
    """-> (image, mask, label, edit type, info). Card `i` is always the same, whatever the build order."""
    icfg = cfg["idcards"]
    seed = int(cfg["dataset"]["seed"]) * 1000003 + i
    rng = random.Random(seed)
    if clean is None:
        clean = rng.random() < float(icfg["clean_fraction"])
    weights = dict(icfg.get("realistic_weights") or WEIGHTS)
    if ai_edit is None:
        weights.pop("ai_face", None)
    kind = rng.choices(list(weights), list(weights.values()))[0]
    after = kind in ("field_redraw", "face_swap") and rng.random() < 0.7
    long_side = int(icfg.get("photo_long_side", 1024))
    # The card, its photo and what happens to the file are fixed first, the same way for clean and edited
    # cards. Only the edit is drawn again when it leaves no trace, so camera settings give nothing away.
    r = random.Random(seed * 101)
    t = card_look(r.choice(TEMPLATES), r)
    fields = make_fields(r, seed, tuple(icfg.get("locales", ["en_US"])))
    py0, px0, py1, px1 = (int(t.photo_box[1] * CARD_H), int(t.photo_box[0] * CARD_W),
                          int(t.photo_box[3] * CARD_H), int(t.photo_box[2] * CARD_W))
    face, face_info = faces.get(py1 - py0, px1 - px0, r)
    styles = genuine_styles(t, fields, r)
    layers = render_base(t, fields, face, seed, styles)
    phone = r.random() < float(icfg.get("phone_photo_prob", 0.85))
    s_mark, s_wear, s_scene = (r.randrange(2**31) for _ in range(3))
    cam, sending = camera_settings(r, not phone), sending_settings(r)
    info = {"template": t.name, **face_info, "capture": "phone_photo" if phone else "flat_scan"}
    none = np.zeros(layers.base.shape[:2], np.float32)

    def scene(card, mask):
        card = wear(add_specimen(card, random.Random(s_mark)), random.Random(s_wear))
        q = random.Random(s_scene)
        return place(card, mask, q, long_side, backgrounds) if phone else scan(card, mask, q)

    shot, no_mask = scene(layers.base, none)
    photo = camera(shot, cam)
    if clean:
        img, m = send(photo, no_mask, sending)
        return img, m, 0, "none", info
    for k in range(TRIES):
        r = random.Random(seed * 211 + k)
        if kind == "field_redraw":  # an edit made in the photo can be flawless in style; one on the card cannot
            e = change_field(layers, styles, r, r.choice([0, 0, 1, 1, 2]) if after else r.choice([1, 2, 2, 3]))
        elif kind == "field_patch":
            e = patch_field(layers, r)
        elif kind == "face_swap":
            e = swap_face(layers, r, faces, not after)
        else:
            out, m, ai_info = ai_face(layers, r, ai_edit)
            e = FlatEdit(out, layers.base, m, "ai_face", ai_info)
        edited, mask = scene(e.card, e.mask)
        genuine = camera(scene(e.genuine, none)[0], cam)
        extra = {}
        if after:
            img, mask, extra["history"] = paste_into_photo(photo, edited, mask, cam, r)
        else:
            img = camera(edited, cam)
        img, m = send(img, mask, sending)
        tr = trace(img, send(genuine, mask, sending)[0], m)
        if m.sum() >= 30 and is_visible(tr):
            stage = "after_photo" if after else "before_photo"
            return img, m, 1, e.kind, {**info, **e.info, **extra, "fraud": e.kind, "stage": stage, "trace": tr, "tries": k + 1}
    # nothing visible came out of any try (very rare): an honest clean card is better than a wrong label
    return make_realistic_card(i, cfg, faces, ai_edit, backgrounds, clean=True)
