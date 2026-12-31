"""Stronger training (needs a GPU): fine-tune the last CLIP blocks end to end.

Starts from the linear probe if you give one, then unfreezes the last few transformer
blocks of CLIP and trains them on images with random JPEG compression, blur and
resizing, so the detector learns subtler traces and holds up on shared images.

python -m regiondet.whole_image.train_finetune --manifest data/train_openfake.csv data/train_tiny.csv \
    --init checkpoints/whole_image --out checkpoints/finetune --train-blocks 4 --epochs 3
"""

from __future__ import annotations

import argparse
import math
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .augment import eval_transform, train_transform
from .config import DEFAULT_BACKBONE, DEFAULT_HOLDOUT, LABEL_FAKE
from .data import ManifestDataset, read_manifest, split_holdout, summarize
from .metrics import binary_metrics
from .model import Detector, autocast, load_clip_vision, load_detector, pick_device


@torch.no_grad()
def predict_probs(model, loader, device):
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        with autocast(device):
            logits = model(x.to(device))
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(labels), np.concatenate(probs)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backbone", default=DEFAULT_BACKBONE)
    ap.add_argument("--init", help="Start from this checkpoint folder (e.g. the probe)")
    ap.add_argument("--holdout", nargs="*", default=DEFAULT_HOLDOUT)
    ap.add_argument("--train-blocks", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5, help="Learning rate for CLIP blocks")
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--val-fraction", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=0, help="Stop early (0 = no limit)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = pick_device()
    rows = [r for m in a.manifest for r in read_manifest(m)]
    rows, held, missing = split_holdout(rows, a.holdout)
    print(f"Held out from training: {sorted({r.generator for r in held}) or 'none found'}")
    rng = random.Random(a.seed)
    rng.shuffle(rows)
    n_val = max(1, int(len(rows) * a.val_fraction))
    val_rows, train_rows = rows[:n_val], rows[n_val:]
    print("Training set:\n" + summarize(train_rows))

    backbone = a.backbone
    if a.init:
        model, init_info = load_detector(a.init, device="cpu")
        backbone = init_info["backbone"]
        model.set_trainable(a.train_blocks)
    else:
        model = Detector(load_clip_vision(a.backbone), train_blocks=a.train_blocks)
    model.to(device)

    train_loader = DataLoader(ManifestDataset(train_rows, train_transform(True)),
                              batch_size=a.batch_size, shuffle=True, num_workers=a.workers,
                              drop_last=True, pin_memory=device == "cuda")
    val_loader = DataLoader(ManifestDataset(val_rows, eval_transform()),
                            batch_size=a.batch_size * 2, num_workers=a.workers)

    n_fake = sum(r.label == LABEL_FAKE for r in train_rows)
    n_real = len(train_rows) - n_fake
    pos_weight = torch.tensor([n_real / max(1, n_fake)], device=device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    head_params = list(model.head.parameters())
    enc_params = [p for p in model.encoder.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": enc_params, "lr": a.lr},
                             {"params": head_params, "lr": a.head_lr}],
                            weight_decay=a.weight_decay)
    total = a.epochs * len(train_loader)
    if a.max_steps:
        total = min(total, a.max_steps)
    warmup = max(1, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total)))))
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    best, step = -1.0, 0
    for epoch in range(a.epochs):
        model.train()
        t0, running = time.time(), 0.0
        for i, (x, y) in enumerate(train_loader):
            x, y = x.to(device, non_blocking=True), y.float().to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                loss = loss_fn(model(x).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item()
            step += 1
            if i % 50 == 0:
                print(f"epoch {epoch + 1} step {i}/{len(train_loader)} loss {running / (i + 1):.4f} "
                      f"({time.time() - t0:.0f}s)")
            if a.max_steps and step >= a.max_steps:
                break
        labels, probs = predict_probs(model, val_loader, device)
        m = binary_metrics(labels, probs)
        score = m.get("balanced_accuracy", m["accuracy"])
        print(f"epoch {epoch + 1}: validation balanced accuracy {score * 100:.2f}%, "
              f"AUC {m.get('roc_auc', float('nan')):.4f}")
        if score > best:
            best = score
            model.save(a.out, backbone, metrics={"validation": m},
                       extra={"method": f"CLIP fine-tune, last {a.train_blocks} blocks",
                              "holdout": a.holdout, "epochs_done": epoch + 1,
                              "trained_on_generators": sorted({r.generator for r in train_rows
                                                               if r.label == LABEL_FAKE}),
                              "train_images": len(train_rows)})
            print(f"Saved best model to {a.out}")
        if a.max_steps and step >= a.max_steps:
            break


if __name__ == "__main__":
    main()
