"""Build the edited-photo dataset.

For every licensed photo:
  1. decide its split (train/val/test) by photo, so the same photo never appears in two splits
  2. keep it clean (about half, label 0, empty mask) or apply one edit (label 1)
  3. save image + mask PNG and one manifest row with licence, attribution, edit type and settings

Held-out edits (dataset.holdout_edits) are never used in train/val, only in test, so the test
measures how the model copes with an editing tool it never saw.

Run:  python -m regiondet.data.build_dataset --config configs/default.yaml
"""
from __future__ import annotations

import argparse
import hashlib
import random
from pathlib import Path

import numpy as np
from tqdm import tqdm

from ..edits.registry import EditPicker
from ..utils.config import load_config, resolve, set_by_dots
from ..utils.io import load_rgb, resize_long_side, save_mask, save_rgb, seed_everything, write_jsonl
from .sources import collect


def split_of(photo_id: str, val: float, test: float, seed: int) -> str:
    h = int(hashlib.sha1(f"{seed}:{photo_id}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if h < test else "val" if h < test + val else "train"


def build(cfg: dict) -> Path:
    dcfg = cfg["dataset"]
    seed = int(dcfg["seed"])
    seed_everything(seed)
    rng = random.Random(seed)
    raw = resolve(cfg["paths"]["raw"])
    out = resolve(cfg["paths"]["dataset"])
    photos = collect(cfg, raw)
    if len(photos) < 2:
        raise SystemExit("Fewer than 2 photos collected - enable a source in the config.")
    picker = EditPicker(dcfg["edit_weights"], cfg["ai_inpaint"])
    holdout = set(dcfg.get("holdout_edits") or [])
    long_side = int(dcfg.get("photo_long_side", 1024))
    if ("ai_inpaint" in picker.edits and cfg["ai_inpaint"]["backend"] in ("sdxl_inpaint", "flux_fill")
            and not cfg["ai_inpaint"].get("commercial_use_cleared", False)):
        print("NOTE: ai_inpaint backend", cfg["ai_inpaint"]["backend"],
              "is not cleared for commercial use (see configs/default.yaml). Fine for research/dev.")
    rows = []
    for ph in tqdm(photos, desc="editing"):
        split = split_of(ph.id, float(dcfg["val_fraction"]), float(dcfg["test_fraction"]), seed)
        img = resize_long_side(load_rgb(ph.path), long_side)
        base = {"photo_id": ph.id, "split": split, "source": ph.source, "licence": ph.licence,
                "attribution": ph.attribution, "url": ph.url, "kind": "photo"}
        if rng.random() < float(dcfg["clean_fraction"]):
            ip = out / "images" / f"{ph.id}_clean.png"
            save_rgb(img, ip)
            rows.append({**base, "image": ip.relative_to(out).as_posix(), "mask": None, "label": 0, "edit_type": "none"})
            continue
        exclude = set() if split == "test" else holdout
        edit = picker.pick(rng, exclude)
        ctx = {}
        if edit.name == "splice":
            donor = rng.choice([p for p in photos if p.id != ph.id])
            ctx = {"donor": load_rgb(donor.path), "donor_info": {"id": donor.id}}
            base["donor_attribution"] = donor.attribution
        res = edit(img, rng, **ctx)
        if res.mask.sum() == 0:  # the edit changed nothing visible: store as clean
            ip = out / "images" / f"{ph.id}_clean.png"
            save_rgb(img, ip)
            rows.append({**base, "image": ip.relative_to(out).as_posix(), "mask": None, "label": 0, "edit_type": "none"})
            continue
        ip = out / "images" / f"{ph.id}_{res.edit_type}.png"
        mp = out / "masks" / f"{ph.id}_{res.edit_type}.png"
        save_rgb(res.image, ip)
        save_mask(res.mask, mp)
        rows.append({**base, "image": ip.relative_to(out).as_posix(), "mask": mp.relative_to(out).as_posix(), "label": 1,
                     "edit_type": res.edit_type, "edit_info": res.info,
                     "mask_fraction": round(float(res.mask.mean()), 5)})
    n = write_jsonl(rows, out / "manifest.jsonl")
    stats = {s: sum(r["split"] == s for r in rows) for s in ("train", "val", "test")}
    print(f"wrote {n} rows to {out / 'manifest.jsonl'}  splits={stats}  edited={sum(r['label'] for r in rows)}")
    return out / "manifest.jsonl"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", action="append", default=[], help="override, e.g. --set sources.unsplash_lite.max_images=500")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    for kv in a.set:
        k, v = kv.split("=", 1)
        set_by_dots(cfg, k, v)
    build(cfg)


if __name__ == "__main__":
    main()
