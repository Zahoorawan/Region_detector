"""Data: sample images from Hugging Face datasets into a local folder + manifest.

A manifest is a CSV with one row per image:
    path, label (0 = real, 1 = fake), generator, source, split
Every later step (features, training, evaluation) reads manifests, so you can also
build one from your own folders with `manifest_from_folders`.
"""

from __future__ import annotations

import csv
import io
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

from PIL import Image
from torch.utils.data import Dataset

from .augment import resize_short_side
from .config import LABEL_FAKE, LABEL_REAL, SOURCES, Source

MANIFEST_FIELDS = ["path", "label", "generator", "source", "split"]


@dataclass
class Row:
    path: str
    label: int
    generator: str
    source: str
    split: str


# ----------------------------------------------------------------------------- manifests

def write_manifest(rows: Iterable[Row], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow(r.__dict__)


def read_manifest(path: str | Path) -> list[Row]:
    path = Path(path)
    with path.open() as f:
        rows = []
        for d in csv.DictReader(f):
            p = Path(d["path"])
            if not p.is_absolute():
                p = path.parent / p
            rows.append(Row(str(p), int(d["label"]), d["generator"], d["source"], d["split"]))
    return rows


def manifest_from_folders(real_dir: str, fake_dir: str, split: str = "train",
                          source: str = "local") -> list[Row]:
    """Build a manifest from two folders of images (e.g. the old REAL/FAKE layout)."""
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    rows = []
    for d, label, gen in [(real_dir, LABEL_REAL, "real"), (fake_dir, LABEL_FAKE, "unknown")]:
        for p in sorted(Path(d).rglob("*")):
            if p.suffix.lower() in exts:
                rows.append(Row(str(p), label, gen, source, split))
    return rows


def summarize(rows: list[Row]) -> str:
    c = Counter((r.label, r.generator) for r in rows)
    lines = [f"{len(rows)} images "
             f"({sum(r.label == LABEL_REAL for r in rows)} real, "
             f"{sum(r.label == LABEL_FAKE for r in rows)} fake)"]
    for (label, gen), n in sorted(c.items()):
        lines.append(f"  {'real' if label == LABEL_REAL else 'fake'}  {gen:<32} {n}")
    return "\n".join(lines)


def split_holdout(rows: list[Row], holdout: list[str]) -> tuple[list[Row], list[Row], list[str]]:
    """Separate rows of held-out generators. Returns (kept, held_out, names_not_found)."""
    wanted = {h.lower() for h in holdout}
    present = {r.generator.lower() for r in rows}
    kept = [r for r in rows if r.generator.lower() not in wanted]
    held = [r for r in rows if r.generator.lower() in wanted]
    missing = sorted(h for h in holdout if h.lower() not in present)
    return kept, held, missing


def is_holdout(generator: str, holdout: list[str]) -> bool:
    return generator.lower() in {h.lower() for h in holdout}


# ----------------------------------------------------------------------------- torch dataset

class ManifestDataset(Dataset):
    def __init__(self, rows: list[Row], transform):
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        with Image.open(r.path) as im:
            img = im.convert("RGB")
        return self.transform(img), r.label


# ----------------------------------------------------------------------------- HF sampling

def _to_label(value, source: Source) -> int:
    if isinstance(value, str):
        return LABEL_REAL if value.lower() in {str(v).lower() for v in source.real_values} \
            else LABEL_FAKE
    return LABEL_REAL if value in source.real_values else LABEL_FAKE


def _to_pil(value) -> Image.Image:
    if callable(value):  # lazily decoded image
        value = value()
    if isinstance(value, Image.Image):
        return value
    if isinstance(value, dict) and value.get("bytes"):
        return Image.open(io.BytesIO(value["bytes"]))
    if isinstance(value, (bytes, bytearray)):
        return Image.open(io.BytesIO(value))
    raise ValueError(f"Unsupported image value: {type(value)}")


def _shard_files(source: Source, split: str) -> list[str]:
    """Parquet shards for one split, so we can read many shards at once for variety."""
    if not source.shard_dir:
        return []
    try:
        from huggingface_hub import list_repo_files
        files = list_repo_files(source.repo, repo_type="dataset")
    except Exception as e:  # network or API trouble: fall back to plain streaming
        print(f"Could not list shards ({e}); using plain streaming.")
        return []
    prefix = f"{source.shard_dir}/{split}-"
    return sorted(f for f in files if f.startswith(prefix) and f.endswith(".parquet"))


def iter_source(name: str, split: str, seed: int = 0, num_shards: int = 12,
                shuffle_buffer: int = 200) -> Iterator[dict]:
    """Yield raw rows of a source, mixed across shards so generators are interleaved.

    The shuffle buffer is kept small because each row holds a full image; a large buffer
    of big images overflows Arrow's 2 GB array limit.
    """
    from datasets import interleave_datasets, load_dataset

    source = SOURCES[name]
    if not source.streaming:
        ds = load_dataset(source.repo, source.config, split=split)
        gen_feature = ds.features.get(source.generator_col)
        # Read the small label columns once; decode an image only if it is kept.
        labels = ds[source.label_col]
        gens = ds[source.generator_col] if source.generator_col in ds.column_names \
            else ["unknown"] * len(ds)
        if gen_feature is not None and hasattr(gen_feature, "int2str"):
            gens = [gen_feature.int2str(g) for g in gens]
        order = list(range(len(ds)))
        random.Random(seed).shuffle(order)
        for i in order:
            yield {source.label_col: labels[i], source.generator_col: gens[i],
                   source.image_col: (lambda i=i: ds[i][source.image_col])}
        return

    shards = _shard_files(source, split)
    if shards:
        rng = random.Random(seed)
        rng.shuffle(shards)
        chosen = shards[:num_shards]
        print(f"Reading {len(chosen)} of {len(shards)} shards at once.")
        def _open(f):
            url = f"hf://datasets/{source.repo}/{f}"
            try:  # small read batches keep memory low with many shards open
                return load_dataset("parquet", data_files=url, split="train",
                                    streaming=True, batch_size=64)
            except (TypeError, ValueError):
                return load_dataset("parquet", data_files=url, split="train", streaming=True)

        streams = [_open(f) for f in chosen]
        ds = interleave_datasets(streams, stopping_strategy="all_exhausted")
    else:
        ds = load_dataset(source.repo, source.config, split=split, streaming=True)
    try:  # keep raw bytes; decode only the images we keep (much faster)
        from datasets import Image as HFImage
        ds = ds.cast_column(source.image_col, HFImage(decode=False))
    except Exception:
        pass
    ds = ds.shuffle(seed=seed, buffer_size=shuffle_buffer)
    yield from ds


def sample_from_hub(name: str, split: str, out_dir: str | Path, per_generator: int,
                    n_real: int | None = None, max_scan: int = 50_000,
                    max_side: int = 512, save_format: str = "jpg", seed: int = 0,
                    num_shards: int = 12, include: list[str] | None = None,
                    exclude: list[str] | None = None) -> list[Row]:
    """Stream a source and save up to `per_generator` fakes per generator, plus reals.

    Every image is resized so its short side is at most `max_side` and saved in the same
    format for both classes, which removes the easiest "real vs fake" shortcut (file
    format and size) before training starts.
    """
    source = SOURCES[name]
    out_dir = Path(out_dir)
    n_real = n_real if n_real is not None else 10**9
    include_l = {g.lower() for g in include} if include else None
    exclude_l = {g.lower() for g in (exclude or [])}

    counts: dict[tuple[int, str], int] = defaultdict(int)
    real_total = 0
    rows: list[Row] = []
    scanned = 0
    for raw in iter_source(name, split, seed=seed, num_shards=num_shards):
        scanned += 1
        if scanned > max_scan:
            print(f"Stopped after scanning {max_scan} rows (max_scan).")
            break
        label = _to_label(raw[source.label_col], source)
        gen = str(raw.get(source.generator_col, "unknown"))
        if label == LABEL_FAKE:
            if include_l and gen.lower() not in include_l:
                continue
            if gen.lower() in exclude_l or counts[(label, gen)] >= per_generator:
                continue
        else:
            if real_total >= n_real:
                continue
        try:
            img = _to_pil(raw[source.image_col]).convert("RGB")
        except Exception as e:
            print(f"Skipping unreadable image: {e}")
            continue
        if max_side and min(img.size) > max_side:
            img = resize_short_side(img, max_side)

        idx = counts[(label, gen)]
        safe_gen = "".join(c if c.isalnum() or c in "-._" else "_" for c in gen)
        rel = Path(name) / split / ("real" if label == LABEL_REAL else "fake") / safe_gen / \
            f"{idx:06d}.{save_format}"
        dest = out_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if save_format == "jpg":
            img.save(dest, format="JPEG", quality=96)
        else:
            img.save(dest, format="PNG")
        rows.append(Row(str(rel), label, gen, name, split))
        counts[(label, gen)] += 1
        if label == LABEL_REAL:
            real_total += 1
        if len(rows) % 500 == 0:
            n_fake_gens = sum(1 for (l, _g) in counts if l == LABEL_FAKE)
            print(f"  saved {len(rows)} (scanned {scanned}; {n_fake_gens} generators so far)")
    return rows
