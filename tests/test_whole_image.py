"""End-to-end smoke test on synthetic images with a tiny random CLIP (runs offline).

It checks that every step runs and that files connect: features -> probe -> evaluate
-> predict -> fine-tune. It says nothing about real accuracy.
"""

import json
import random

import numpy as np
import pytest
from PIL import Image

from regiondet.whole_image import evaluate, features, predict, train_finetune, train_probe
from regiondet.whole_image.data import Row, read_manifest, write_manifest


def _make_image(path, fake, seed):
    rng = np.random.default_rng(seed)
    h, w = rng.integers(240, 400, size=2)
    img = rng.normal(128, 30, size=(h, w, 3))
    if fake:  # a regular grid, like an upsampling artifact
        img[::8, :, :] += 60
        img[:, ::8, :] += 60
    Image.fromarray(np.clip(img, 0, 255).astype("uint8")).save(path)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    rows = []
    gens = [("real", 0), ("genA", 1), ("genB", 1), ("genHeld", 1)]
    i = 0
    for split in ["train", "test"]:
        for gen, label in gens:
            for k in range(12 if gen == "real" else 6):
                p = root / split / gen / f"{k}.png"
                p.parent.mkdir(parents=True, exist_ok=True)
                _make_image(p, label == 1, i)
                i += 1
                rows.append(Row(str(p.relative_to(root)), label, gen, "synthetic", split))
    write_manifest([r for r in rows if r.split == "train"], root / "train.csv")
    write_manifest([r for r in rows if r.split == "test"], root / "test.csv")
    return root


def test_manifest_roundtrip(data):
    rows = read_manifest(data / "train.csv")
    assert len(rows) == 30 and all((data / r.path).exists() or r.path.startswith("/") for r in rows)


def test_full_pipeline(data, tmp_path):
    random.seed(0)
    feats = tmp_path / "train.npz"
    features.main(["--manifest", str(data / "train.csv"), "--out", str(feats),
                   "--backbone", "tiny-random", "--aug-copies", "1",
                   "--batch-size", "8", "--workers", "0"])
    probe = tmp_path / "probe"
    train_probe.main(["--features", str(feats), "--out", str(probe),
                      "--holdout", "genHeld", "--C", "0.1", "1.0"])
    info = json.loads((probe / "detector.json").read_text())
    assert info["trained_on_generators"] == ["genA", "genB"]

    res = tmp_path / "res"
    evaluate.main(["--checkpoint", str(probe), "--manifest", str(data / "test.csv"),
                   "--out", str(res), "--batch-size", "8", "--workers", "0"])
    results = json.loads((res / "results.json").read_text())
    assert results["unseen_generators"] == ["genHeld"]
    assert set(results["robustness"]) == {"jpeg75", "jpeg50", "half_size"}
    assert (res / "results.md").read_text().startswith("## Results")

    pred = predict.Predictor(str(probe), device="cpu")
    img = Image.open(next((data / "test" / "genA").glob("*.png")))
    assert 0.0 <= pred.prob_ai(img) <= 1.0

    ft = tmp_path / "ft"
    train_finetune.main(["--manifest", str(data / "train.csv"), "--init", str(probe),
                         "--out", str(ft), "--train-blocks", "1", "--epochs", "1",
                         "--batch-size", "4", "--workers", "0", "--holdout", "genHeld"])
    ft_info = json.loads((ft / "detector.json").read_text())
    assert ft_info["backbone"] == "tiny-random" and ft_info["train_blocks"] == 1
    evaluate.main(["--checkpoint", str(ft), "--manifest", str(data / "test.csv"),
                   "--out", str(tmp_path / "res_ft"), "--robustness", "jpeg75",
                   "--batch-size", "8", "--workers", "0"])
