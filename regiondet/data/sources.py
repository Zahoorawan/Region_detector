"""Collect real photos that allow commercial use, with licence and attribution kept per photo.

unsplash_lite  Unsplash Lite dataset (~25k photos). Its terms allow commercial and
               non-commercial use but NOT redistributing the images: never upload the
               downloaded photos (or this data/ folder) to GitHub or a public dataset.
               Read TERMS.md inside the download.
open_images    Open Images V7 rows whose License field is CC BY 2.0 only (attribution needed).
               The maintainers give no warranty per image, so we keep author + URL for each.
local_folder   your own photos (you own them). Never real people's ID cards.
synthetic      procedural pictures made by our own code - only for offline tests.

Each source yields PhotoRecord(id, path, source, licence, attribution, url).
"""
from __future__ import annotations

import csv
import io
import random
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import requests
from PIL import Image
from tqdm import tqdm

from ..utils.io import resize_long_side, save_rgb

UNSPLASH_LITE_URL = "https://unsplash.com/data/lite/latest"
OPEN_IMAGES_META = {
    "train": "https://storage.googleapis.com/openimages/2018_04/train/train-images-boxable-with-rotation.csv",
    "validation": "https://storage.googleapis.com/openimages/2018_04/validation/validation-images-with-rotation.csv",
    "test": "https://storage.googleapis.com/openimages/2018_04/test/test-images-with-rotation.csv",
}
CC_BY_2 = "creativecommons.org/licenses/by/2.0"
USER_AGENT = "regiondet-dataset-builder/0.1"


@dataclass
class PhotoRecord:
    id: str
    path: str
    source: str
    licence: str
    attribution: str
    url: str = ""

    def to_dict(self):
        return asdict(self)


def _download(url: str, dest: Path, timeout: int = 60) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    with requests.get(url, stream=True, timeout=timeout, headers={"User-Agent": USER_AGENT}) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
        tmp.replace(dest)
    return dest


def _fetch_image(url: str, dest: Path, long_side: int) -> bool:
    try:
        r = requests.get(url, timeout=30, headers={"User-Agent": USER_AGENT})
        r.raise_for_status()
        im = Image.open(io.BytesIO(r.content)).convert("RGB")
        save_rgb(resize_long_side(np.array(im), long_side), dest, quality=95)
        return True
    except Exception:
        return False


UNSPLASH_MANUAL_STEPS = """
Unsplash Lite could not be downloaded automatically ({err}).
The site sometimes refuses downloads that don't come from a web browser. To use it:
  1. Open https://unsplash.com/data/lite/latest in your web browser (no sign-up needed for Lite).
     It downloads a zip of about 700 MB.
  2. Move that zip to:  {dest}
     (or keep it anywhere and run with  --set sources.unsplash_lite.zip_path="C:/path/to/the.zip")
  3. Run the same command again.
Carrying on without Unsplash photos for now.
"""


def unsplash_lite(raw_dir: Path, max_images: int, long_side: int, seed: int,
                  zip_path: str | None = None) -> Iterator[PhotoRecord]:
    root = raw_dir / "unsplash_lite"
    default_zip = root / "unsplash-research-dataset-lite-latest.zip"
    if zip_path:
        zpath = Path(zip_path)
        if not zpath.exists():
            raise FileNotFoundError(f"sources.unsplash_lite.zip_path not found: {zpath}")
    else:
        zpath = _download(UNSPLASH_LITE_URL, default_zip, timeout=300)
    if not zipfile.is_zipfile(zpath):
        if zpath == default_zip:
            zpath.unlink(missing_ok=True)  # e.g. a web page saved instead of the zip
        raise ValueError(f"{zpath.name} is not a zip file")
    with zipfile.ZipFile(zpath) as z:
        name = next(n for n in z.namelist() if Path(n).name.startswith("photos.tsv")
                    or Path(n).name.startswith("photos.csv"))
        text = z.read(name).decode("utf-8")
        for n in z.namelist():
            if n.upper().endswith("TERMS.MD"):
                (root / "TERMS.md").write_bytes(z.read(n))
    csv.field_size_limit(10**7)
    rows = list(csv.DictReader(io.StringIO(text), delimiter="\t", quoting=csv.QUOTE_NONE))
    random.Random(seed).shuffle(rows)
    got = tried = 0
    for row in tqdm(rows, desc="unsplash_lite", total=min(len(rows), max_images)):
        if got >= max_images:
            break
        if tried >= 50 and got == 0:
            raise ConnectionError("the first 50 Unsplash image downloads all failed")
        pid = row["photo_id"]
        dest = root / "images" / f"{pid}.jpg"
        url = row["photo_image_url"] + f"?w={long_side}&q=90&fm=jpg"
        tried += 1
        if dest.exists() or _fetch_image(url, dest, long_side):
            got += 1
            who = " ".join(x for x in [row.get("photographer_first_name", ""),
                                       row.get("photographer_last_name", "")] if x).strip()
            yield PhotoRecord(f"unsplash_{pid}", str(dest), "unsplash_lite", "Unsplash Lite terms (no redistribution)",
                              f"Photo by {who or row.get('photographer_username', 'unknown')} on Unsplash",
                              row.get("photo_url", ""))


def open_images(raw_dir: Path, max_images: int, long_side: int, seed: int, split: str = "train") -> Iterator[PhotoRecord]:
    root = raw_dir / "open_images"
    meta = _download(OPEN_IMAGES_META[split], root / f"{split}-meta.csv", timeout=600)
    rows = []
    with open(meta, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            lic = (row.get("License") or "").rstrip("/")
            rot = (row.get("Rotation") or "0").strip()
            if rot not in ("", "0", "0.0"):  # skip photos that need rotating
                continue
            if lic.endswith(CC_BY_2):  # CC BY 2.0 only - no BY-SA, BY-NC, BY-ND
                rows.append(row)
    random.Random(seed).shuffle(rows)
    got = tried = 0
    for row in tqdm(rows, desc="open_images", total=min(len(rows), max_images)):
        if got >= max_images:
            break
        if tried >= 50 and got == 0:
            raise ConnectionError("the first 50 Open Images downloads all failed")
        tried += 1
        iid = row["ImageID"]
        dest = root / "images" / f"{iid}.jpg"
        url = row.get("Thumbnail300KURL") or row["OriginalURL"]
        if long_side > 640 and row.get("OriginalURL"):
            url = row["OriginalURL"]
        if dest.exists() or _fetch_image(url, dest, long_side):
            got += 1
            yield PhotoRecord(f"oi_{iid}", str(dest), "open_images", "CC BY 2.0",
                              f"{row.get('Title', '')} by {row.get('Author', 'unknown')} ({row.get('AuthorProfileURL', '')})",
                              row.get("OriginalLandingURL", ""))


def local_folder(path: str | Path, max_images: int, long_side: int, out_dir: Path) -> Iterator[PhotoRecord]:
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    files = sorted(p for p in Path(path).rglob("*") if p.suffix.lower() in exts)[:max_images]
    for p in files:
        dest = out_dir / "local" / (p.stem + ".png")
        if not dest.exists():
            from ..utils.io import load_rgb
            save_rgb(resize_long_side(load_rgb(p), long_side), dest)
        yield PhotoRecord(f"local_{p.stem}", str(dest), "local_folder", "owned by the user", "own photo")


def synthetic_photo(rng: random.Random, h: int, w: int) -> np.ndarray:
    """A procedural 'photo': smooth gradient, shapes, texture and camera-like noise."""
    import cv2
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    c0 = np.array([rng.randint(0, 255) for _ in range(3)], np.float32)
    c1 = np.array([rng.randint(0, 255) for _ in range(3)], np.float32)
    t = (xx / w * rng.uniform(0, 1) + yy / h * rng.uniform(0, 1))[..., None]
    img = c0 * (1 - t / max(t.max(), 1e-6)) + c1 * (t / max(t.max(), 1e-6))
    img = img.astype(np.uint8).copy()
    for _ in range(rng.randint(4, 12)):
        col = tuple(rng.randint(0, 255) for _ in range(3))
        if rng.random() < 0.5:
            cv2.circle(img, (rng.randint(0, w), rng.randint(0, h)), rng.randint(5, max(6, w // 5)), col, -1)
        else:
            p = (rng.randint(0, w), rng.randint(0, h))
            cv2.rectangle(img, p, (p[0] + rng.randint(5, w // 3), p[1] + rng.randint(5, h // 3)), col, -1)
    img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 2.0))
    noise = np.random.default_rng(rng.randrange(2**31)).normal(0, rng.uniform(2, 6), img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def synthetic(out_dir: Path, n: int, size: int, seed: int) -> Iterator[PhotoRecord]:
    rng = random.Random(seed)
    for i in range(n):
        dest = out_dir / "synthetic" / f"syn_{i:05d}.png"
        if not dest.exists():
            save_rgb(synthetic_photo(rng, size, int(size * rng.uniform(0.75, 1.33))), dest)
        yield PhotoRecord(f"syn_{i:05d}", str(dest), "synthetic", "our own code", "generated")


def collect(cfg: dict, raw_dir: Path) -> list[PhotoRecord]:
    """Run every enabled source from the config and return the photo list."""
    scfg = cfg["sources"]
    long_side = int(cfg["dataset"].get("photo_long_side", 1024))
    seed = int(cfg["dataset"]["seed"])
    out: list[PhotoRecord] = []
    if scfg["synthetic"]["enabled"]:
        out += list(synthetic(raw_dir, int(scfg["synthetic"]["max_images"]), int(scfg["synthetic"].get("size", 256)), seed))
    if scfg["local_folder"]["enabled"]:
        out += list(local_folder(scfg["local_folder"]["path"], int(scfg["local_folder"]["max_images"]), long_side, raw_dir))
    shortfall = 0
    if scfg["unsplash_lite"]["enabled"]:
        u = scfg["unsplash_lite"]
        want = int(u["max_images"])
        got: list[PhotoRecord] = []
        try:
            for rec in unsplash_lite(raw_dir, want, long_side, seed, u.get("zip_path")):
                got.append(rec)
        except Exception as e:  # network refusal, bad zip, ...
            print(UNSPLASH_MANUAL_STEPS.format(err=f"{type(e).__name__}: {e}",
                                               dest=raw_dir / "unsplash_lite" / "unsplash-research-dataset-lite-latest.zip"))
        out += got
        shortfall = max(0, want - len(got))
    if scfg["open_images"]["enabled"]:
        oi = scfg["open_images"]
        n = int(oi["max_images"])
        if shortfall and oi.get("make_up_shortfall", True):
            print(f"Taking {shortfall} extra Open Images photos to make up for the missing Unsplash ones.")
            n += shortfall
        try:
            out += list(open_images(raw_dir, n, long_side, seed, oi.get("split", "train")))
        except Exception as e:
            print(f"Open Images could not be downloaded ({type(e).__name__}: {e}). "
                  "Check your internet connection and run again.")
    print(f"photos collected: {len(out)} " + str({s: sum(r.source == s for r in out) for s in sorted({r.source for r in out})}))
    return out
