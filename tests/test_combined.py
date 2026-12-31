"""The two checks together: verdict rules, flagged boxes, the API and the web page (offline, no real models)."""
import io

import numpy as np
from PIL import Image

from regiondet.infer.combined import CombinedDetector, WholeImageCheck, flagged_regions, verdict_for


class FakeRegion:
    def __init__(self, edited):
        self.edited = edited

    def __call__(self, rgb, kind="photo"):
        heat = np.zeros(rgb.shape[:2], np.float32)
        if self.edited:
            heat[10:30, 20:60] = 0.9
        mask = (heat >= 0.5).astype(np.uint8)
        return {"edited_probability": 0.9 if self.edited else 0.1, "edited": self.edited, "heatmap": heat,
                "mask": mask, "edited_area_fraction": float(mask.mean())}


class FakeAI:
    def __init__(self, p):
        self.p = p

    def prob_ai(self, img):
        if self.p is None:
            raise OSError("CLIP is not downloaded")
        return self.p


IMG = np.full((100, 200, 3), 120, np.uint8)


def detector(edited, p):
    return CombinedDetector(FakeRegion(edited), WholeImageCheck(predictor=FakeAI(p)))


def test_verdicts():
    assert verdict_for(False, 0.1) == "clean"
    assert verdict_for(False, 0.55) == "maybe_ai"
    assert verdict_for(False, 0.9) == "ai_generated"
    assert verdict_for(True, 0.55) == "edited"
    assert verdict_for(True, 0.9) == "both"
    assert verdict_for(True, None) == "edited" and verdict_for(False, None) == "clean"


def test_regions_are_fractions_of_the_photo():
    m = np.zeros((100, 200), np.uint8)
    m[10:30, 20:60] = 1
    m[70:80, 150:160] = 1
    big, small = flagged_regions(m)
    assert (big["x"], big["y"], big["width"], big["height"]) == (0.1, 0.1, 0.2, 0.2)
    assert big["area_fraction"] == 0.04 and small["area_fraction"] == 0.005


def test_ai_check_is_skipped_for_cards_and_never_breaks_the_region_check():
    r = detector(False, 0.99)(IMG, "idcard")
    assert r["ai_status"] == "skipped_idcard" and r["ai_probability"] is None and r["verdict"] == "clean"
    r = detector(True, None)(IMG)
    assert r["ai_status"] == "unavailable" and r["verdict"] == "edited" and len(r["regions"]) == 1


def test_api_and_page():
    from fastapi.testclient import TestClient
    from regiondet.api import server
    old = server._predictor
    try:
        server.set_predictor(FakeRegion(True), WholeImageCheck(predictor=FakeAI(0.9)))
        c = TestClient(server.app)
        buf = io.BytesIO()
        Image.fromarray(IMG).save(buf, format="PNG")
        j = c.post("/predict", files={"file": ("x.png", buf.getvalue(), "image/png")}).json()
        assert j["verdict"] == "both" and j["ai_probability"] == 0.9 and j["edited"] and len(j["regions"]) == 1
        page = c.get("/")
        assert page.status_code == 200 and "Region Detector" in page.text
        for name in ("woodpecker.jpg", "card.jpg", "lily.jpg", "CREDITS.md"):
            assert c.get(f"/static/examples/{name}").status_code == 200
    finally:
        server._predictor = old


def test_heat_layer_is_clear_where_nothing_was_found():
    from regiondet.api.server import heat_layer
    layer = heat_layer(np.array([[0.0, 1.0]], np.float32))
    assert layer[0, 0, 3] == 0 and layer[0, 1, 3] > 200 and layer[0, 1, 0] > layer[0, 1, 2]
