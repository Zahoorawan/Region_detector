"""Honest evaluation on a separate test set.

Reports overall accuracy and AUC, accuracy for each generator, a seen vs unseen
(held-out) split, and how much accuracy holds up when images are JPEG-compressed or
shrunk, as happens when they are shared online.

python -m regiondet.whole_image.evaluate --checkpoint checkpoints/whole_image \
    --manifest data/test_openfake.csv --out results/probe
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms as T

from .augment import HalfSize, JpegCompress, eval_transform
from .data import ManifestDataset, read_manifest, summarize
from .metrics import binary_metrics, markdown_table, per_generator, seen_vs_unseen
from .model import autocast, load_detector, pick_device


def degraded_transform(kind: str):
    base = eval_transform()
    if kind == "clean":
        return base
    if kind.startswith("jpeg"):
        return T.Compose([JpegCompress(int(kind[4:])), base])
    if kind == "half_size":
        return T.Compose([HalfSize(), base])
    raise ValueError(kind)


@torch.no_grad()
def run(model, rows, transform, device, batch_size=64, workers=2):
    loader = DataLoader(ManifestDataset(rows, transform), batch_size=batch_size,
                        num_workers=workers)
    probs = []
    for x, _ in loader:
        with autocast(device):
            logits = model(x.to(device))
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(probs) if probs else np.zeros(0)


def pct(v):
    return "n/a" if v is None else f"{v * 100:.1f}%"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--holdout", nargs="*", default=None,
                    help="Unseen generators (default: the list saved with the checkpoint)")
    ap.add_argument("--robustness", nargs="*", default=["jpeg75", "jpeg50", "half_size"])
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)

    device = pick_device()
    model, info = load_detector(a.checkpoint, device=device)
    holdout = a.holdout if a.holdout is not None else info.get("holdout", [])
    trained_on = {g.lower() for g in info.get("trained_on_generators", [])}
    rows = [r for m in a.manifest for r in read_manifest(m)]
    print("Test set:\n" + summarize(rows))
    labels = np.array([r.label for r in rows])
    gens = [r.generator for r in rows]
    threshold = float(info.get("threshold", 0.5))

    # A generator counts as unseen if it was held out, or simply never in training data.
    unseen = sorted({g for r, g in zip(rows, gens)
                     if r.label == 1 and (g.lower() not in trained_on or
                                          g.lower() in {h.lower() for h in holdout})})

    results = {"checkpoint": str(a.checkpoint), "method": info.get("method"),
               "backbone": info.get("backbone"), "threshold": threshold,
               "unseen_generators": unseen}
    probs = run(model, rows, degraded_transform("clean"), device, a.batch_size, a.workers)
    results["overall"] = binary_metrics(labels, probs, threshold)
    results["per_generator"] = per_generator(labels, probs, gens, threshold)
    results["seen_vs_unseen"] = seen_vs_unseen(labels, probs, gens, unseen, threshold)
    results["robustness"] = {}
    for kind in a.robustness:
        p = run(model, rows, degraded_transform(kind), device, a.batch_size, a.workers)
        results["robustness"][kind] = binary_metrics(labels, p, threshold)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2))

    o = results["overall"]
    md = [f"## Results: {info.get('method', 'detector')}", "",
          f"Test images: {o['n']}. Threshold {threshold}.", "",
          "| Metric | Value |", "|---|---:|",
          f"| Accuracy | {pct(o['accuracy'])} |",
          f"| Balanced accuracy | {pct(o.get('balanced_accuracy'))} |",
          f"| Real images correct | {pct(o['real_accuracy'])} |",
          f"| AI images caught | {pct(o['fake_accuracy'])} |",
          f"| ROC AUC | {o.get('roc_auc', float('nan')):.3f} |", ""]
    sv = results["seen_vs_unseen"]
    if sv:
        md += ["### Seen vs unseen generators", "",
               "| Group | Balanced accuracy | AI images caught | AUC |", "|---|---:|---:|---:|"]
        for k, m in sv.items():
            md.append(f"| {k.replace('_', ' ')} | {pct(m.get('balanced_accuracy'))} | "
                      f"{pct(m['fake_accuracy'])} | {m.get('roc_auc', float('nan')):.3f} |")
        md.append("")
    if results["robustness"]:
        md += ["### Robustness to sharing (JPEG and resizing)", "",
               "| Condition | Balanced accuracy | AUC |", "|---|---:|---:|",
               f"| clean | {pct(o.get('balanced_accuracy'))} | {o.get('roc_auc', float('nan')):.3f} |"]
        for k, m in results["robustness"].items():
            md.append(f"| {k} | {pct(m.get('balanced_accuracy'))} | {m.get('roc_auc', float('nan')):.3f} |")
        md.append("")
    md += ["### Per generator", "", markdown_table(results["per_generator"], unseen), ""]
    (out / "results.md").write_text("\n".join(md))
    print("\n".join(md))
    print(f"Saved {out / 'results.json'} and {out / 'results.md'}")


if __name__ == "__main__":
    main()
