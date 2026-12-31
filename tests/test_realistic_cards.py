"""Realistic mock cards: edits leave a trace, masks cover them, SPECIMEN stays, clean cards are clean."""
import random

import numpy as np
import pytest

from regiondet.edits.ai_inpaint import AIInpaint
from regiondet.idcards import realistic as R
from regiondet.idcards.faces import FacePool, silhouette
from regiondet.idcards.fields import make_fields
from regiondet.idcards.render import render_base
from regiondet.idcards.templates import TEMPLATES
from regiondet.utils.config import load_config

CFG = load_config("configs/cards_v2.yaml")
AI = AIInpaint(CFG["ai_inpaint"])


def layers_for(k):
    r = random.Random(k)
    t = R.card_look(TEMPLATES[k % len(TEMPLATES)], r)
    f = make_fields(r, k)
    st = R.genuine_styles(t, f, r)
    return render_base(t, f, silhouette(300, 250, r), k, st), st, r


def test_flat_edits_stay_inside_their_mask():
    for k in range(40):
        L, st, r = layers_for(k)
        e = [lambda: R.change_field(L, st, r, k % 4), lambda: R.patch_field(L, r),
             lambda: R.swap_face(L, r, FacePool(), True)][k % 3]()
        assert e.mask.sum() > 0
        for img in (e.card, e.genuine):
            changed = np.abs(img.astype(int) - L.base.astype(int)).max(-1) > 0
            assert not (changed & (e.mask < 0.5)).any() or e.kind == "face_swap", (k, e.info)


def test_text_fits_on_the_card():
    for k in range(60):
        L, _, _ = layers_for(k)
        for f, (_, _, _, x1) in L.value_boxes.items():
            assert x1 <= L.template.fields[f][2] * R.CARD_W + 8, (k, f)


def test_paste_changes_nothing_outside_the_mask():
    L, st, r = layers_for(3)
    e = R.change_field(L, st, r, 0)
    cam = R.camera_settings(r, True)
    photo = R.camera(L.base, cam)
    for _ in range(8):
        out, mask, _ = R.paste_into_photo(photo, e.card, e.mask, cam, r)
        assert not ((np.abs(out.astype(int) - photo.astype(int)).max(-1) > 0) & (mask < 0.5)).any()


@pytest.mark.parametrize("start", [0, 8])
def test_cards_are_repeatable_and_edits_leave_a_trace(start):
    kinds = set()
    for i in range(start, start + 8):
        img, m, label, kind, info = R.make_realistic_card(i, CFG, FacePool(), AI)
        assert img.dtype == np.uint8 and img.shape[:2] == m.shape and bool(m.sum()) == bool(label)
        if label:
            assert R.is_visible(info["trace"]) and info["stage"] in ("after_photo", "before_photo")
        kinds.add(kind)
    again = R.make_realistic_card(start, CFG, FacePool(), AI)[0]
    assert (again == R.make_realistic_card(start, CFG, FacePool(), AI)[0]).all() and len(kinds) > 1


def test_every_card_goes_through_the_specimen_step(monkeypatch):
    seen = []
    real = R.add_specimen
    monkeypatch.setattr(R, "add_specimen", lambda c, r: seen.append(1) or real(c, r))
    for clean in (True, False):
        seen.clear()
        R.make_realistic_card(5, CFG, FacePool(), AI, clean=clean)
        assert seen
