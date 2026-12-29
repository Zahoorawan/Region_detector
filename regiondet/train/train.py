"""Train the hybrid detector on the photo dataset and the mock ID cards together.

Run (GPU):  python -m regiondet.train.train --config configs/default.yaml
Quick look: python -m regiondet.train.train --set train.epochs=1 --set train.max_steps=20

Saves checkpoints/last.pt every epoch and checkpoints/best.pt when the validation score
(mean of pixel F1 and image AUC) improves; logs every epoch to results/train_log.jsonl.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader

from ..data.dataset import EditDataset
from ..eval.metrics import MetricAccumulator
from ..model.hybrid import build_model, save_checkpoint
from ..utils.config import amp_dtype_for, load_config, resolve, set_by_dots
from ..utils.io import seed_everything
from .losses import total_loss


def manifests(cfg) -> list[Path]:
    out = []
    for key in cfg["train"].get("datasets", ["dataset", "idcards"]):
        out.append(resolve(cfg["paths"][key]) / "manifest.jsonl")
    return out


def device_of(cfg):
    want = cfg["train"].get("device", "auto")
    if want == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return want


@torch.no_grad()
def validate(model, loader, device, threshold=0.5, amp_dtype=None, max_batches=None):
    model.eval()
    acc = MetricAccumulator(threshold)
    for bi, b in enumerate(loader):
        if max_batches and bi >= max_batches:
            break
        x = b["image"].to(device)
        with torch.autocast(device_type=device.split(":")[0], dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(x)
        prob = torch.sigmoid(out["mask_logits"].float()).cpu().numpy()[:, 0]
        score = torch.sigmoid(out["image_logit"].float()).cpu().numpy()
        for i in range(x.shape[0]):
            acc.add(prob[i], b["mask"][i, 0].numpy(), b["valid"][i, 0].numpy(), score[i], int(b["label"][i]),
                    b["kind"][i])
    return acc.summary()


def run(cfg) -> dict:
    tcfg = cfg["train"]
    seed_everything(int(tcfg.get("seed", 0)))
    device = device_of(cfg)
    size = int(cfg["image_size"])
    mans = manifests(cfg)
    train_ds = EditDataset(mans, "train", size, train=True, degrade_prob=float(tcfg["degrade_prob"]))
    val_ds = EditDataset(mans, "val", size, train=False)
    if len(train_ds) == 0:
        raise SystemExit(f"No training rows found in {mans}. Build the datasets first.")
    print(f"device={device} train={len(train_ds)} val={len(val_ds)} image_size={size}")
    nw = int(tcfg.get("num_workers", 4))
    tl = DataLoader(train_ds, batch_size=int(tcfg["batch_size"]), shuffle=True, num_workers=nw, drop_last=len(train_ds) > int(tcfg["batch_size"]),
                    pin_memory=device.startswith("cuda"), persistent_workers=nw > 0)
    vl = DataLoader(val_ds, batch_size=int(tcfg.get("val_batch_size", tcfg["batch_size"])), shuffle=False, num_workers=nw)
    model = build_model(cfg["model"]).to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_all/1e6:.1f}M total, {n_train/1e6:.1f}M trained")
    opt = torch.optim.AdamW(model.param_groups(float(tcfg["lr"]), float(tcfg["backbone_lr"]), float(tcfg["weight_decay"])))
    epochs = int(tcfg["epochs"])
    max_steps = tcfg.get("max_steps")
    accum = int(tcfg.get("grad_accum", 1))
    steps_total = epochs * math.ceil(len(tl) / accum) if not max_steps else int(max_steps)
    warm = max(1, int(0.05 * steps_total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, steps_total)))))
    amp_dtype = amp_dtype_for(device) if tcfg.get("amp", True) else None
    if amp_dtype is not None:
        print("mixed precision:", str(amp_dtype).replace("torch.", ""))
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    ck_dir = resolve(cfg["paths"]["checkpoints"])
    log_path = resolve(cfg["paths"]["results"]) / "train_log.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    best, step, history = -1.0, 0, []
    lw = cfg["train"].get("loss_weights", {})
    for ep in range(epochs):
        model.train()
        train_ds.epoch = ep
        t0, losses = time.time(), []
        opt.zero_grad(set_to_none=True)
        for bi, b in enumerate(tl):
            b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}
            with torch.autocast(device_type=device.split(":")[0], dtype=amp_dtype, enabled=amp_dtype is not None):
                out = model(b["image"])
            loss, parts = total_loss(out, b, **lw)
            scaler.scale(loss / accum).backward()
            if (bi + 1) % accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
                step += 1
            losses.append(float(loss.detach()))
            if bi % int(tcfg.get("log_every", 50)) == 0:
                print(f"ep {ep+1}/{epochs} it {bi}/{len(tl)} loss {np.mean(losses[-50:]):.4f} {parts}")
            if max_steps and step >= int(max_steps):
                break
        val = validate(model, vl, device, float(cfg["eval"]["threshold"]), amp_dtype,
                       tcfg.get("val_max_batches")) if len(val_ds) else {}
        score = np.nanmean([v for v in (val.get("pixel_f1"), val.get("image_auc")) if v is not None] or [np.nan])
        rec = {"epoch": ep + 1, "step": step, "train_loss": float(np.mean(losses)) if losses else None,
               "val": val, "val_score": None if np.isnan(score) else float(score), "seconds": round(time.time() - t0, 1)}
        history.append(rec)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec))
        save_checkpoint(model, cfg, ck_dir / "last.pt", rec)
        if not np.isnan(score) and score > best:
            best = float(score)
            save_checkpoint(model, cfg, ck_dir / "best.pt", rec)
        if max_steps and step >= int(max_steps):
            break
    if best < 0:  # no validation possible: keep the last weights as 'best'
        save_checkpoint(model, cfg, ck_dir / "best.pt", history[-1] if history else {})
    return {"best_val_score": best if best >= 0 else None, "history": history}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    for kv in a.set:
        k, v = kv.split("=", 1)
        set_by_dots(cfg, k, v)
    run(cfg)


if __name__ == "__main__":
    main()
