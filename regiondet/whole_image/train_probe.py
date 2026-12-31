"""Fast training: a logistic-regression "probe" on frozen CLIP features.

This is the UnivFD recipe (Ojha et al., CVPR 2023): CLIP already understands images
very well, so a simple linear classifier on its features separates real from fake and
carries over to generators it never saw. It trains in about a minute, even on a CPU,
once features are extracted.

python -m regiondet.whole_image.train_probe --features features/train.npz --out checkpoints/whole_image
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .config import DEFAULT_HOLDOUT
from .metrics import binary_metrics


def group_split(image_index: np.ndarray, labels: np.ndarray, generators: np.ndarray,
                val_fraction: float, seed: int):
    """Hold out whole images (all their augmented copies) for validation,
    stratified by generator."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(image_index)
    gen_of = {}
    for ii, g in zip(image_index, generators):
        gen_of.setdefault(ii, g)
    val_imgs = set()
    by_gen = {}
    for ii in uniq:
        by_gen.setdefault(gen_of[ii], []).append(ii)
    for g, items in by_gen.items():
        items = np.array(items)
        rng.shuffle(items)
        k = max(1, int(round(len(items) * val_fraction))) if len(items) > 1 else 0
        val_imgs.update(items[:k].tolist())
    is_val = np.array([ii in val_imgs for ii in image_index])
    return ~is_val, is_val


def fold_scaler(clf, scaler, dim: int):
    """Turn StandardScaler + LogisticRegression into one linear layer (weight, bias)."""
    w = clf.coef_.reshape(-1) / scaler.scale_
    b = float(clf.intercept_[0] - np.sum(clf.coef_.reshape(-1) * scaler.mean_ / scaler.scale_))
    return torch.tensor(w, dtype=torch.float32).view(1, dim), torch.tensor([b], dtype=torch.float32)


def main(argv=None):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", nargs="+", required=True, help=".npz files from regiondet.whole_image.features")
    ap.add_argument("--out", required=True)
    ap.add_argument("--holdout", nargs="*", default=DEFAULT_HOLDOUT,
                    help="Generators to keep out of training (tested later as 'unseen')")
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--C", nargs="*", type=float, default=[0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    parts = [np.load(f, allow_pickle=False) for f in a.features]
    X = np.concatenate([p["features"] for p in parts]).astype(np.float32)
    y = np.concatenate([p["labels"] for p in parts])
    gens = np.concatenate([p["generators"] for p in parts]).astype(str)
    offset, idx = 0, []
    for p in parts:
        idx.append(p["image_index"] + offset)
        offset += int(p["image_index"].max()) + 1 if len(p["image_index"]) else 0
    image_index = np.concatenate(idx)
    backbone = str(parts[0]["backbone"])

    held = {h.lower() for h in a.holdout}
    keep = np.array([g.lower() not in held for g in gens])
    dropped = sorted(set(gens[~keep]))
    print(f"Held out from training: {dropped or 'none found'}")
    X, y, gens, image_index = X[keep], y[keep], gens[keep], image_index[keep]

    tr, va = group_split(image_index, y, gens, a.val_fraction, a.seed)
    scaler = StandardScaler().fit(X[tr])
    Xtr, Xva = scaler.transform(X[tr]), scaler.transform(X[va])

    import inspect
    # Newer scikit-learn renames C to alpha (= 1 / C); support both.
    use_alpha = "alpha" in inspect.signature(LogisticRegression).parameters
    best = None
    for C in a.C:
        reg = {"alpha": 1.0 / C} if use_alpha else {"C": C}
        clf = LogisticRegression(max_iter=3000, class_weight="balanced", **reg)
        clf.fit(Xtr, y[tr])
        p = clf.predict_proba(Xva)[:, 1]
        m = binary_metrics(y[va], p)
        score = m.get("balanced_accuracy", m["accuracy"])
        print(f"C={C:<6} val balanced accuracy {score * 100:.2f}%  AUC {m.get('roc_auc', float('nan')):.4f}")
        if best is None or score > best[0]:
            best = (score, C, clf, m)
    score, C, clf, val_metrics = best
    print(f"Best C={C}: validation balanced accuracy {score * 100:.2f}%")

    dim = X.shape[1]
    w, b = fold_scaler(clf, scaler, dim)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"head.1.weight": w, "head.1.bias": b}, out / "detector.pt")
    info = {"backbone": backbone, "train_blocks": 0, "feature_dim": dim, "threshold": 0.5,
            "method": "linear probe on frozen CLIP features", "C": C,
            "holdout": a.holdout, "trained_on_generators": sorted(set(gens[y == 1])),
            "train_images": int(len(np.unique(image_index[tr]))),
            "metrics": {"validation": val_metrics}}
    (out / "detector.json").write_text(json.dumps(info, indent=2))
    print(f"Saved probe to {out}")


if __name__ == "__main__":
    main()
