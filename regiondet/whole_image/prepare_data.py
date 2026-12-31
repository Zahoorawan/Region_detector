"""Download a balanced sample of real and AI images from Hugging Face.

Examples
--------
# Training images: up to 400 per generator from OpenFake's train split
python -m regiondet.whole_image.prepare_data --source openfake --split train --per-generator 400 \
    --n-real 12000 --out data --manifest data/train_openfake.csv

# Test images from OpenFake's separate test split
python -m regiondet.whole_image.prepare_data --source openfake --split test --per-generator 100 \
    --n-real 3000 --out data --manifest data/test_openfake.csv
"""

from __future__ import annotations

import argparse

from .config import SOURCES
from .data import sample_from_hub, summarize, write_manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=sorted(SOURCES), required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", default="data", help="Folder for the saved images")
    ap.add_argument("--manifest", required=True, help="CSV to write (inside --out)")
    ap.add_argument("--per-generator", type=int, default=300,
                    help="Max fake images per generator")
    ap.add_argument("--n-real", type=int, default=None,
                    help="Max real images (default: 20 x per-generator)")
    ap.add_argument("--max-scan", type=int, default=60_000,
                    help="Stop after reading this many rows from the stream")
    ap.add_argument("--max-side", type=int, default=512,
                    help="Shrink images so the short side is at most this")
    ap.add_argument("--format", choices=["jpg", "png"], default="jpg")
    ap.add_argument("--num-shards", type=int, default=12,
                    help="Parquet shards read at once (more = more variety, more memory)")
    ap.add_argument("--include", nargs="*", help="Only keep these generators")
    ap.add_argument("--exclude", nargs="*", help="Skip these generators")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    n_real = a.n_real if a.n_real is not None else 20 * a.per_generator
    src = SOURCES[a.source]
    print(f"Source: {src.repo} ({src.config or 'default'}), split {a.split}. License: {src.license}")
    rows = sample_from_hub(a.source, a.split, a.out, a.per_generator, n_real=n_real,
                           max_scan=a.max_scan, max_side=a.max_side, save_format=a.format,
                           seed=a.seed, num_shards=a.num_shards, include=a.include,
                           exclude=a.exclude)
    from pathlib import Path
    manifest = Path(a.manifest)
    # Store paths relative to the manifest's folder so the data folder can be moved.
    out = Path(a.out).resolve()
    base = manifest.parent.resolve()
    for r in rows:
        r.path = str((out / r.path).relative_to(base)) if (out / r.path).is_relative_to(base) \
            else str(out / r.path)
    write_manifest(rows, manifest)
    print(summarize(rows))
    print(f"Manifest written to {manifest}")


if __name__ == "__main__":
    main()
