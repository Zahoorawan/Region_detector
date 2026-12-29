"""Source parsers, offline: fake Unsplash Lite zip and fake Open Images CSV (no network)."""
import zipfile

import numpy as np

from regiondet.data import sources
from regiondet.utils.io import save_rgb


def _fake_fetch(url, dest, long_side):
    save_rgb(np.full((40, 60, 3), 128, np.uint8), dest)
    return True


def test_unsplash_and_open_images(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    zp = raw / "unsplash_lite" / "unsplash-research-dataset-lite-latest.zip"
    zp.parent.mkdir(parents=True)
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("photos.tsv000", "photo_id\tphoto_url\tphoto_image_url\tphotographer_username\tphotographer_first_name\t"
                   "photographer_last_name\tphoto_description\n"
                   "abc\thttps://unsplash.com/photos/abc\thttps://images.unsplash.com/abc\tjo\tJo\tDoe\ta \"quoted\" desc\n"
                   "def\thttps://unsplash.com/photos/def\thttps://images.unsplash.com/def\tmo\tMo\t\t\n")
        z.writestr("TERMS.md", "terms")
    oi = raw / "open_images" / "train-meta.csv"
    oi.parent.mkdir(parents=True)
    oi.write_text("ImageID,Subset,OriginalURL,OriginalLandingURL,License,AuthorProfileURL,Author,Title,OriginalSize,"
                  "OriginalMD5,Thumbnail300KURL,Rotation\n"
                  "a1,train,https://x/a1.jpg,https://x/a1,https://creativecommons.org/licenses/by/2.0/,https://x/u,Ann,T1,1,m,https://x/a1t.jpg,0\n"
                  "a2,train,https://x/a2.jpg,https://x/a2,https://creativecommons.org/licenses/by-sa/2.0/,https://x/u,Bo,T2,1,m,,0\n"
                  "a3,train,https://x/a3.jpg,https://x/a3,https://creativecommons.org/licenses/by/2.0/,https://x/u,Cy,T3,1,m,,90\n")
    monkeypatch.setattr(sources, "_download", lambda url, dest, timeout=60: dest)
    monkeypatch.setattr(sources, "_fetch_image", _fake_fetch)
    u = list(sources.unsplash_lite(raw, 10, 256, 0))
    assert {r.id for r in u} == {"unsplash_abc", "unsplash_def"}
    assert any("Jo Doe" in r.attribution for r in u)
    assert (raw / "unsplash_lite" / "TERMS.md").exists()
    o = list(sources.open_images(raw, 10, 256, 0, "train"))
    assert [r.id for r in o] == ["oi_a1"]  # BY-SA and rotated rows dropped
    assert o[0].licence == "CC BY 2.0" and "Ann" in o[0].attribution


def test_unsplash_refused_falls_back_to_open_images(tmp_path, monkeypatch, capsys):
    """If unsplash.com refuses the download, the run goes on with extra Open Images photos."""
    calls = {}

    def refuse(url, dest, timeout=60):
        raise ConnectionError("403 Forbidden")

    def fake_oi(raw_dir, n, long_side, seed, split="train"):
        calls["n"] = n
        return iter([sources.PhotoRecord(f"oi_{i}", "x", "open_images", "CC BY 2.0", "a") for i in range(n)])

    monkeypatch.setattr(sources, "_download", refuse)
    monkeypatch.setattr(sources, "open_images", fake_oi)
    cfg = {"sources": {"synthetic": {"enabled": False}, "local_folder": {"enabled": False},
                       "unsplash_lite": {"enabled": True, "max_images": 5},
                       "open_images": {"enabled": True, "max_images": 3}},
           "dataset": {"seed": 0, "photo_long_side": 256}}
    out = sources.collect(cfg, tmp_path)
    assert calls["n"] == 8 and len(out) == 8
    assert "unsplash.com/data/lite/latest" in capsys.readouterr().out


def test_unsplash_manual_zip_path(tmp_path, monkeypatch):
    zp = tmp_path / "my-download.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("photos.tsv000", "photo_id\tphoto_url\tphoto_image_url\tphotographer_username\n"
                   "zz\thttps://unsplash.com/photos/zz\thttps://images.unsplash.com/zz\tjo\n")
    monkeypatch.setattr(sources, "_download", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no download")))
    monkeypatch.setattr(sources, "_fetch_image", _fake_fetch)
    recs = list(sources.unsplash_lite(tmp_path / "raw", 5, 256, 0, zip_path=str(zp)))
    assert [r.id for r in recs] == ["unsplash_zz"]
