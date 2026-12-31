"""Sampling logic test with a small in-memory dataset (no network)."""

import pytest

datasets = pytest.importorskip("datasets")
from PIL import Image

from regiondet.whole_image import config, data


def _fake_dataset(n=60):
    rows = {"image": [], "label": [], "model": []}
    gens = ["real", "flux", "sdxl", "midjourney-7"]
    for i in range(n):
        g = gens[i % 4]
        rows["image"].append(Image.new("RGB", (700, 600), (i * 4 % 255, 10, 10)))
        rows["label"].append("real" if g == "real" else "fake")
        rows["model"].append("laion" if g == "real" else g)
    return datasets.Dataset.from_dict(rows).cast_column("image", datasets.Image())


def test_sample_quota(tmp_path, monkeypatch):
    ds = _fake_dataset()
    monkeypatch.setitem(config.SOURCES, "toy", config.Source(
        repo="toy", config=None, image_col="image", label_col="label", generator_col="model",
        real_values=("real",), streaming=False))
    monkeypatch.setattr(datasets, "load_dataset", lambda *a, **k: ds)
    rows = data.sample_from_hub("toy", "train", tmp_path, per_generator=4, n_real=5,
                                max_side=256, exclude=["sdxl"])
    gens = sorted({r.generator for r in rows})
    assert gens == ["flux", "laion", "midjourney-7"]
    assert sum(r.label == 0 for r in rows) == 5
    assert all(sum(r.generator == g for r in rows) == 4 for g in ["flux", "midjourney-7"])
    with Image.open(tmp_path / rows[0].path) as im:
        assert min(im.size) == 256
