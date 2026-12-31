"""Metrics, with a breakdown per generator and for seen vs held-out generators."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .config import LABEL_FAKE, LABEL_REAL


def binary_metrics(labels, probs, threshold: float = 0.5) -> dict:
    labels = np.asarray(labels).astype(int)
    probs = np.asarray(probs, dtype=float)
    preds = (probs >= threshold).astype(int)
    out = {"n": int(len(labels)), "accuracy": float((preds == labels).mean()) if len(labels) else 0.0}
    real, fake = labels == LABEL_REAL, labels == LABEL_FAKE
    out["real_accuracy"] = float((preds[real] == LABEL_REAL).mean()) if real.any() else None
    out["fake_accuracy"] = float((preds[fake] == LABEL_FAKE).mean()) if fake.any() else None
    if out["real_accuracy"] is not None and out["fake_accuracy"] is not None:
        out["balanced_accuracy"] = (out["real_accuracy"] + out["fake_accuracy"]) / 2
        try:
            from sklearn.metrics import average_precision_score, roc_auc_score
            out["roc_auc"] = float(roc_auc_score(labels, probs))
            out["average_precision"] = float(average_precision_score(labels, probs))
        except ValueError:
            pass
    return out


def per_generator(labels, probs, generators, threshold: float = 0.5) -> dict:
    """Share of images classified correctly, for each generator (and each real source)."""
    labels = np.asarray(labels)
    probs = np.asarray(probs)
    by_name = defaultdict(set)
    for g, y in zip(generators, labels):
        by_name[g].add(int(y))
    groups = defaultdict(list)
    for i, (g, y) in enumerate(zip(generators, labels)):
        # Some sources (e.g. Reddit) use one name for both real and fake images.
        key = g if len(by_name[g]) == 1 else f"{g} ({'real' if y == LABEL_REAL else 'fake'})"
        groups[key].append(i)
    out = {}
    for g, idx in sorted(groups.items()):
        y, p = labels[idx], probs[idx]
        preds = (p >= threshold).astype(int)
        out[g] = {"n": len(idx), "label": "real" if y[0] == LABEL_REAL else "fake",
                  "accuracy": float((preds == y).mean())}
    return out


def seen_vs_unseen(labels, probs, generators, holdout, threshold: float = 0.5) -> dict:
    """Metrics on real + seen fakes, and on real + unseen (held-out) fakes."""
    labels = np.asarray(labels)
    probs = np.asarray(probs)
    held = {h.lower() for h in holdout}
    is_real = labels == LABEL_REAL
    is_held = np.array([g.lower() in held for g in generators])
    res = {}
    for name, fake_mask in [("seen_generators", (~is_real) & (~is_held)),
                            ("unseen_generators", (~is_real) & is_held)]:
        if fake_mask.any():
            mask = is_real | fake_mask
            res[name] = binary_metrics(labels[mask], probs[mask], threshold)
    return res


def markdown_table(per_gen: dict, holdout: list[str]) -> str:
    held = {h.lower() for h in holdout}
    lines = ["| Generator / source | Type | Images | Accuracy |", "|---|---|---:|---:|"]
    for g, m in sorted(per_gen.items(), key=lambda kv: (kv[1]["label"], kv[0].lower())):
        kind = m["label"]
        if kind == "fake":
            base = g[:-len(" (fake)")] if g.endswith(" (fake)") else g
            kind = "fake, unseen" if base.lower() in held else "fake, seen"
        lines.append(f"| {g} | {kind} | {m['n']} | {m['accuracy'] * 100:.1f}% |")
    return "\n".join(lines)
