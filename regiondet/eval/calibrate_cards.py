"""Choose, on the VALIDATION cards only, how to join whole-card and section results and where to
put the decision point. Writes a copy of the checkpoint with these settings inside.

Run: python -m regiondet.eval.calibrate_cards --config configs/zoom_cards.yaml --checkpoint IN.pt --out OUT.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from ..data.dataset import letterbox, load_rows
from ..infer.zoom import DEFAULTS, HEAT_MODES, SCORE_MODES, join_heat, join_score, zoom_raw
from ..model.hybrid import load_checkpoint
from ..utils.config import amp_dtype_for, load_config, resolve
from ..utils.io import load_mask, load_rgb
from .metrics import pixel_f1_iou


def best_shift(y, z):
    """Decision point with the best mean of (edited caught, clean passed)."""
    y, z = np.asarray(y), np.asarray(z)
    u = np.unique(z)
    cuts = (u[1:] + u[:-1]) / 2 if len(u) > 1 else u
    bal = [((z[y == 1] >= c).mean() + (z[y == 0] < c).mean()) / 2 for c in cuts]
    i = int(np.argmax(bal))
    return float(cuts[i]), float(bal[i])


def calibrate(cfg, checkpoint, out_path, max_cards=None, only_full=False):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_checkpoint(checkpoint, device)
    size, amp = int(ck["image_size"]), amp_dtype_for(device)
    rows = load_rows([resolve(cfg["paths"]["idcards"]) / "manifest.jsonl"], "val")[:max_cards]
    score_modes, heat_modes = (("full",), ("full",)) if only_full else (SCORE_MODES, HEAT_MODES)
    y, z, f1 = [], {m: [] for m in score_modes}, {m: [] for m in heat_modes}
    for r in rows:
        root = Path(r["_root"])
        img = load_rgb(root / r["image"])
        mask = load_mask(root / r["mask"] if r.get("mask") else None, img.shape[:2])
        raw = zoom_raw(model, img, size, device, amp)
        y.append(int(r["label"]))
        for m in score_modes:
            z[m].append(join_score(raw, m))
        if r["label"]:
            for m in heat_modes:
                _, gt, v = letterbox(img, mask, size)
                h = letterbox(img, join_heat(raw, m), size)[1]
                f1[m].append(pixel_f1_iou(h, gt, v)[0])
    auc = {m: float(roc_auc_score(y, z[m])) for m in score_modes}
    f1 = {m: float(np.mean(v)) for m, v in f1.items()}
    sm, hm = max(auc, key=auc.get), max(f1, key=f1.get)
    shift, bal = best_shift(y, z[sm])
    settings = {**DEFAULTS, "score": sm, "heat": hm, "logit_shift": shift}
    report = {"val_cards": len(rows), "auc": auc, "pixel_f1": f1, "balanced_accuracy": bal, "settings": settings}
    print(json.dumps(report, indent=2))
    keep = {k: ck[k] for k in ("state_dict", "model_cfg", "image_size", "extra")}
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({**keep, "card_settings": settings, "card_calibration": report}, out_path)
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-cards", type=int, default=None)
    ap.add_argument("--only-full", action="store_true", help="tune only the decision point, no sections")
    a = ap.parse_args(argv)
    if Path(a.out).resolve() == Path(a.checkpoint).resolve():
        raise SystemExit("--out must be a new file")
    calibrate(load_config(a.config), a.checkpoint, a.out, a.max_cards, a.only_full)


if __name__ == "__main__":
    main()
