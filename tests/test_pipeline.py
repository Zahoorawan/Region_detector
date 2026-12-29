"""End to end on a tiny offline sample: build data -> train -> evaluate -> predict -> API -> demo."""
import base64
import io

import numpy as np
import torch
from PIL import Image

from regiondet.data.dataset import EditDataset
from regiondet.eval.metrics import MetricAccumulator, pixel_f1_iou
from regiondet.model.hybrid import build_model
from regiondet.utils.config import resolve
from regiondet.utils.io import read_jsonl


def test_metrics_known_values():
    gt = np.zeros((10, 10)); gt[:5] = 1
    pred = np.zeros((10, 10)); pred[:5, :5] = 1
    f1, iou = pixel_f1_iou(pred, gt)
    assert abs(f1 - 2 * 25 / (50 + 25)) < 1e-9 and abs(iou - 0.5) < 1e-9
    acc = MetricAccumulator(0.5)
    acc.add(pred, gt, np.ones_like(gt), 0.9, 1)
    acc.add(np.zeros((10, 10)), np.zeros((10, 10)), np.ones_like(gt), 0.1, 0)
    s = acc.summary()
    assert s["image_auc"] == 1.0 and s["image_accuracy"] == 1.0 and s["clean_false_alarm_pixels"] == 0.0


def test_model_shapes_and_ablations():
    for ub, un in ((True, True), (True, False), (False, True)):
        m = build_model({"tiny_random": True, "backbone_size": 126, "noise_channels": [8, 16, 32, 48],
                         "decoder_dim": 16, "use_backbone": ub, "use_noise": un})
        out = m(torch.rand(2, 3, 96, 96))
        assert out["mask_logits"].shape == (2, 1, 96, 96) and out["image_logit"].shape == (2,)


def test_bayar_constraint():
    from regiondet.model.noise_branch import BayarConv
    w = BayarConv().constrained()
    assert torch.allclose(w[:, :, 2, 2], torch.full_like(w[:, :, 2, 2], -1.0))


def test_end_to_end(smoke_cfg, built):
    photos, cards = built
    rows = list(read_jsonl(photos)) + list(read_jsonl(cards))
    assert any(r["label"] == 1 for r in rows) and any(r["label"] == 0 for r in rows)
    for r in rows:
        assert r["licence"] and r["attribution"]
        assert (r["mask"] is None) == (r["label"] == 0)
    ds = EditDataset([photos, cards], "train", 128, train=True, degrade_prob=1.0)
    item = ds[0]
    assert item["image"].shape == (3, 128, 128) and item["mask"].shape == (1, 128, 128)

    from regiondet.train.train import run
    hist = run(smoke_cfg)["history"]
    assert hist and hist[-1]["train_loss"] is not None
    ck = resolve(smoke_cfg["paths"]["checkpoints"]) / "best.pt"
    assert ck.exists()

    from regiondet.eval.evaluate import evaluate
    out = evaluate(smoke_cfg, ck, "test", tests=["none", "jpeg50"], batch_size=4)
    assert set(out["results"]) == {"none", "jpeg50"}

    from regiondet.infer.predict import Predictor, overlay
    pred = Predictor(ck)
    img = np.array(Image.new("RGB", (150, 100), (120, 90, 60)))
    r = pred(img)
    assert r["heatmap"].shape == (100, 150) and 0 <= r["edited_probability"] <= 1
    assert overlay(img, r["heatmap"]).shape == img.shape

    from fastapi.testclient import TestClient
    from regiondet.api import server
    server.set_predictor(pred)
    c = TestClient(server.app)
    assert c.get("/health").json()["status"] == "ok"
    buf = io.BytesIO(); Image.fromarray(img).save(buf, format="JPEG")
    resp = c.post("/predict", files={"file": ("x.jpg", buf.getvalue(), "image/jpeg")})
    assert resp.status_code == 200
    j = resp.json()
    Image.open(io.BytesIO(base64.b64decode(j["mask_png_base64"])))
    assert c.post("/predict", files={"file": ("x.txt", b"not an image", "text/plain")}).status_code == 400

    try:
        import gradio  # noqa: F401
    except ImportError:
        return
    from regiondet.app.gradio_app import build_demo
    assert build_demo(pred) is not None
