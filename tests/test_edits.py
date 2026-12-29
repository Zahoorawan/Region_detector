"""Every edit must change pixels only inside its mask, and the mask must be non-empty."""
import random

import numpy as np
import pytest

from regiondet.augment.degrade import ROBUSTNESS_TESTS, random_degrade
from regiondet.data.sources import synthetic_photo
from regiondet.edits.ai_inpaint import AIInpaint
from regiondet.edits.classic import CopyMove, ObjectRemoval, Splice, TextReplace


@pytest.mark.parametrize("edit", [CopyMove(), Splice(), TextReplace(), ObjectRemoval(), AIInpaint({"backend": "opencv"})])
def test_edit_changes_only_masked_pixels(edit):
    for seed in range(5):
        rng = random.Random(seed)
        img = synthetic_photo(rng, 180, 240)
        ctx = {"donor": synthetic_photo(rng, 200, 200), "donor_info": {"id": "d"}} if edit.name == "splice" else {}
        r = edit(img, rng, **ctx)
        assert r.image.shape == img.shape and r.image.dtype == np.uint8
        changed = np.abs(r.image.astype(int) - img.astype(int)).max(-1) > 0
        assert r.mask.sum() > 0
        assert not (changed & (r.mask < 0.5)).any(), "pixels changed outside the label mask"


def test_degrade_keeps_mask_aligned():
    rng = random.Random(0)
    img = synthetic_photo(rng, 120, 160)
    mask = np.zeros((120, 160), np.float32); mask[30:60, 40:90] = 1
    for name, fn in ROBUSTNESS_TESTS.items():
        i2, m2 = fn(img, mask)
        assert i2.shape[:2] == m2.shape, name
    i3, m3, _ = random_degrade(img, mask, rng)
    assert i3.shape[:2] == m3.shape
