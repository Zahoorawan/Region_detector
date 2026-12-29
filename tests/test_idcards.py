"""Mock ID cards: SPECIMEN always drawn, invented ID format, fraud masks cover every change."""
import random
import re

import numpy as np

from regiondet.idcards.faces import FacePool, silhouette
from regiondet.idcards.fields import fake_id_number, make_fields
from regiondet.idcards.fraud import face_swap, field_edit
from regiondet.idcards.render import add_specimen, render_base
from regiondet.idcards.templates import TEMPLATES

CNIC = re.compile(r"^\d{5}-\d{7}-\d$")


def test_id_number_is_not_cnic_format():
    rng = random.Random(0)
    for _ in range(200):
        n = fake_id_number(rng)
        assert n.startswith("SPC-") and not CNIC.match(n)


def test_specimen_changes_every_card():
    rng = random.Random(1)
    for i, t in enumerate(TEMPLATES):
        L = render_base(t, make_fields(rng, i), silhouette(300, 250, rng), i)
        s = add_specimen(L.base, rng)
        diff = np.abs(s.astype(int) - L.base.astype(int)).max(-1) > 0
        assert diff.mean() > 0.02  # large overlay present
        assert "SPECIMEN" in t.issuer + t.title or "SAMPLE" in t.title or "TEST" in t.issuer or "DEMO" in t.issuer \
            or "INVENTED" in t.issuer or "FICTIONAL" in t.issuer or "Mock" in t.title or "Not Valid" in t.title


def test_fraud_masks_cover_all_changes():
    faces = FacePool()
    for k in range(24):
        rng = random.Random(k)
        t = TEMPLATES[k % len(TEMPLATES)]
        L = render_base(t, make_fields(rng, k), silhouette(300, 250, rng), k)
        if k % 3 == 2:
            out, mask, info = face_swap(L, rng, faces)
        else:
            out, mask, info = field_edit(L, rng, crude=k % 3 == 1)
        changed = np.abs(out.astype(int) - L.base.astype(int)).max(-1) > 0
        assert mask.sum() > 0, info
        assert not (changed & (mask < 0.5)).any(), info


def test_urdu_reshape_fallback(monkeypatch):
    from regiondet.utils import fonts
    monkeypatch.setattr(fonts, "has_raqm", lambda: False)
    text, kw = fonts.prepare_rtl("احمد خان")
    assert kw == {} and len(text) >= 7
