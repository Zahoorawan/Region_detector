import copy
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from regiondet.data.dataset import EditDataset, MixSampler
from regiondet.data.zoom import random_zoom, tile_boxes
from regiondet.eval.calibrate_cards import best_shift, calibrate
from regiondet.utils.config import resolve


def test_tiles_cover_everything():
    for h, w in ((1024, 740), (638, 1012), (300, 300), (50, 900)):
        seen = np.zeros((h, w), bool)
        for y0, x0, y1, x1 in tile_boxes(h, w):
            assert 0 <= y0 < y1 <= h and 0 <= x0 < x1 <= w
            seen[y0:y1, x0:x1] = True
        assert seen.all()


def test_random_zoom_label_matches_mask():
    img = np.zeros((1024, 800, 3), np.uint8)
    mask = np.zeros((1024, 800), np.float32)
    mask[500:532, 300:450] = 1
    rng = random.Random(0)
    labels = []
    for _ in range(200):
        c, m, y = random_zoom(img, mask, rng)
        assert c.shape[:2] == m.shape and y == int(m.sum() > 0)
        labels.append(y)
    assert 0 < sum(labels) < 200
    for _ in range(20):
        assert random_zoom(img, mask, rng, focus=1.0)[1].sum() == mask.sum()
        assert random_zoom(img, mask * 0, rng)[2] == 0


def test_epoch_reaches_loader_workers(built):
    ds = EditDataset(list(built), "train", 64, train=True, degrade_prob=1.0, zoom_prob=1.0)
    dl = DataLoader(ds, batch_size=len(ds), num_workers=1, persistent_workers=True)
    a = next(iter(dl))["image"]
    ds.epoch = 1
    b = next(iter(dl))["image"]
    assert not torch.equal(a, b)


def test_mix_sampler():
    rows = [{"kind": "idcard"}] * 4 + [{"kind": "photo"}] * 10
    s = MixSampler(rows, 0.5)
    first = list(s)
    s.epoch = 1
    assert len(first) == len(s) == 9 and set(range(4)) <= set(first) and set(first) != set(s)


def test_best_shift():
    cut, bal = best_shift([0, 0, 1, 1], [-3, -1, 2, 5])
    assert -1 < cut < 2 and bal == 1.0


def test_zoom_train_calibrate_evaluate_predict(smoke_cfg, built, tmp_path):
    from regiondet.eval.evaluate import evaluate
    from regiondet.infer.predict import Predictor
    from regiondet.train.train import run
    cfg = copy.deepcopy(smoke_cfg)
    cfg["paths"]["checkpoints"], cfg["paths"]["results"] = str(tmp_path / "ck"), str(tmp_path / "res")
    cfg["idcards"]["count"] = 60
    cfg["paths"]["idcards"] = str(tmp_path / "cards")
    from regiondet.idcards.build_cards import build
    build(cfg)
    cfg["train"].update(card_repeat=2, photo_fraction=0.5, zoom_prob=0.7, val_zoom_cards=20)
    rec = run(cfg)["history"][-1]
    assert rec["val"]["cards_zoom"]["n_images"] > 0 and rec["val_score"] is not None
    ck, out = resolve(cfg["paths"]["checkpoints"]) / "best.pt", tmp_path / "cal.pt"
    settings = calibrate(cfg, ck, out)["settings"]
    res = evaluate(cfg, out, "test", tests=["none", "resize0.5"], batch_size=4)
    assert res["meta"]["card_settings"] == settings
    r = Predictor(out)(np.full((90, 140, 3), 120, np.uint8), "idcard")
    assert r["heatmap"].shape == (90, 140) and 0 <= r["edited_probability"] <= 1
