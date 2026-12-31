"""Train the hybrid detector on the photo dataset and the mock ID cards together.

Run (GPU):  python -m regiondet.train.train --config configs/default.yaml
Quick look: python -m regiondet.train.train --set train.epochs=1 --set train.max_steps=20

Continue after a stop:  python -m regiondet.train.train --resume checkpoints/last.pt

Saves checkpoints/last.pt every epoch and checkpoints/best.pt when the validation score
(mean of pixel F1 and image AUC) improves; logs every epoch to results/train_log.jsonl.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader

from ..data.dataset import EditDataset, MixSampler, letterbox, load_rows
from ..eval.metrics import MetricAccumulator
from ..infer.zoom import zoom_predict
from ..model.hybrid import build_model, save_checkpoint
from ..utils.config import amp_dtype_for, load_config, resolve, set_by_dots
from ..utils.io import load_mask, load_rgb, seed_everything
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
    acc, kinds = MetricAccumulator(threshold), {}
    for bi, b in enumerate(loader):
        if max_batches and bi >= max_batches:
            break
        x = b["image"].to(device)
        with torch.autocast(device_type=device.split(":")[0], dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(x)
        prob = np.nan_to_num(torch.sigmoid(out["mask_logits"].float()).cpu().numpy()[:, 0], nan=0.0)
        score = np.nan_to_num(torch.sigmoid(out["image_logit"].float()).cpu().numpy(), nan=0.5)
        for i in range(x.shape[0]):
            for a in (acc, kinds.setdefault(b["kind"][i], MetricAccumulator(threshold))):
                a.add(prob[i], b["mask"][i, 0].numpy(), b["valid"][i, 0].numpy(), score[i], int(b["label"][i]))
    return {**acc.summary(), "by_kind": {k: a.summary() for k, a in kinds.items()}}


@torch.no_grad()
def validate_zoom(model, rows, size, device, threshold=0.5, amp_dtype=None, batch_size=4):
    """ID cards checked whole and in sections, scored on the same grid as validate()."""
    model.eval()
    acc = MetricAccumulator(threshold)
    for r in rows:
        root = Path(r["_root"])
        img = load_rgb(root / r["image"])
        mask = load_mask(root / r["mask"] if r.get("mask") else None, img.shape[:2])
        heat, score = zoom_predict(model, img, size, device, amp_dtype, batch_size=batch_size)
        _, gt, valid = letterbox(img, mask, size)
        acc.add(letterbox(img, heat, size)[1], gt, valid, score, int(r["label"]))
    return acc.summary()


def _mean(vals):
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def _finite_model(model) -> bool:
    return all(torch.isfinite(t).all() for t in list(model.parameters()) + list(model.buffers())
               if t.is_floating_point())


def _bn_buffers(model):
    return [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]


def _to_cpu(obj):
    if torch.is_tensor(obj):
        return obj.detach().to("cpu", copy=True)
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_cpu(v) for v in obj)
    return copy.deepcopy(obj)


def _snapshot(model, opt):
    """A copy of everything training changes (trained weights, BN statistics, optimizer state),
    kept in normal RAM so it costs no GPU memory. Frozen DINOv2 weights never change, so they are
    not copied."""
    trained = {n for n, p in model.named_parameters() if p.requires_grad}
    buffers = {n for n, _ in model.named_buffers()}
    keep = trained | buffers
    return {"model": {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items() if k in keep},
            "opt": _to_cpu(opt.state_dict())}


def _restore(model, opt, snap):
    model.load_state_dict(snap["model"], strict=False)
    opt.load_state_dict(snap["opt"])  # load_state_dict moves state to the parameters' device


def run(cfg) -> dict:
    """Train. Guards against NaN/inf: a batch whose loss is not finite is skipped (and the
    BatchNorm statistics it touched are put back); if the weights themselves ever go bad, the
    last good copy is reloaded and the learning rate halved. cfg['train']['resume'] continues
    from a checkpoint (epoch, best score, and optimizer/scheduler state when the file has them)."""
    tcfg = cfg["train"]
    seed_everything(int(tcfg.get("seed", 0)))
    device = device_of(cfg)
    size = int(cfg["image_size"])
    mans = manifests(cfg)
    rows = load_rows(mans, "train")
    extra_cards = [r for r in rows if r.get("kind") == "idcard"] * (int(tcfg.get("card_repeat", 1)) - 1)
    train_ds = EditDataset(mans, "train", size, train=True, degrade_prob=float(tcfg["degrade_prob"]),
                           rows=rows + extra_cards, zoom_prob=float(tcfg.get("zoom_prob", 0)))
    sampler = MixSampler(train_ds.rows, float(tcfg.get("photo_fraction", 1.0)), int(tcfg.get("seed", 0)))
    val_ds = EditDataset(mans, "val", size, train=False)
    if len(train_ds) == 0:
        raise SystemExit(f"No training rows found in {mans}. Build the datasets first.")
    print(f"device={device} train={len(sampler)} per epoch val={len(val_ds)} image_size={size}")
    nw = int(tcfg.get("num_workers", 4))
    tl = DataLoader(train_ds, batch_size=int(tcfg["batch_size"]), sampler=sampler, num_workers=nw,
                    drop_last=len(sampler) > int(tcfg["batch_size"]),
                    pin_memory=device.startswith("cuda"), persistent_workers=nw > 0)
    vl = DataLoader(val_ds, batch_size=int(tcfg.get("val_batch_size", tcfg["batch_size"])), shuffle=False, num_workers=nw)
    n_zoom = int(tcfg.get("val_zoom_cards", 0))
    zoom_rows = [r for r in val_ds.rows if r.get("kind") == "idcard"][:n_zoom]
    model = build_model(cfg["model"]).to(device)
    if tcfg.get("init_from") and not tcfg.get("resume"):
        model.load_state_dict(torch.load(resolve(tcfg["init_from"]), map_location="cpu", weights_only=False)["state_dict"])
        print(f"starting from the weights in {tcfg['init_from']}")
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_all/1e6:.1f}M total, {n_train/1e6:.1f}M trained")
    opt = torch.optim.AdamW(model.param_groups(float(tcfg["lr"]), float(tcfg["backbone_lr"]), float(tcfg["weight_decay"])))
    epochs = int(tcfg["epochs"])
    max_steps = tcfg.get("max_steps")
    accum = int(tcfg.get("grad_accum", 1))
    steps_total = epochs * math.ceil(len(tl) / accum) if not max_steps else int(max_steps)
    warm = max(1, int(0.05 * steps_total))
    lr_scale = [1.0]  # halved each time the weights have to be restored
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_scale[0] * min(1.0, (s + 1) / warm)
        * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, steps_total)))))
    amp_dtype = amp_dtype_for(device) if tcfg.get("amp", True) else None
    print("precision:", str(amp_dtype).replace("torch.", "") + " mixed" if amp_dtype is not None else "float32")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    ck_dir = resolve(cfg["paths"]["checkpoints"])
    log_path = resolve(cfg["paths"]["results"]) / "train_log.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    best, step, history, start_epoch = -1.0, 0, [], 0

    resume = tcfg.get("resume")
    if resume:
        ck = torch.load(resolve(resume), map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"])
        if not _finite_model(model):
            raise SystemExit(f"{resume} holds broken (NaN) weights; resume from checkpoints/best.pt instead.")
        extra = ck.get("extra") or {}
        start_epoch = int(extra.get("epoch", 0))
        step = int(extra.get("step", 0))
        best = float(ck.get("best_val_score") or extra.get("val_score") or -1.0)
        if ck.get("optimizer"):
            opt.load_state_dict(ck["optimizer"])
            if ck.get("scaler") and scaler.is_enabled():
                scaler.load_state_dict(ck["scaler"])
            lr_scale[0] = float(ck.get("lr_scale", 1.0))
        import warnings
        with warnings.catch_warnings():  # put the learning-rate schedule where it was
            warnings.simplefilter("ignore")
            for _ in range(step):
                sched.step()
        print(f"resumed from {resume}: finished epoch {start_epoch}, step {step}, best score so far "
              f"{best:.4f}" + ("" if ck.get("optimizer") else " (optimizer state starts fresh)"))
        if start_epoch >= epochs:
            print(f"Already trained {start_epoch} of {epochs} epochs; raise train.epochs to train more.")

    def save(path, rec):
        save_checkpoint(model, cfg, path, rec, {"optimizer": opt.state_dict(), "scaler": scaler.state_dict(),
                                                "best_val_score": best, "lr_scale": lr_scale[0]})

    lw = cfg["train"].get("loss_weights", {})
    check_every = int(tcfg.get("nan_check_every", 100))
    good = _snapshot(model, opt)
    skipped = restores = 0
    for ep in range(start_epoch, epochs):
        model.train()
        train_ds.epoch = sampler.epoch = ep
        t0, losses = time.time(), []
        opt.zero_grad(set_to_none=True)
        bns = _bn_buffers(model)
        for bi, b in enumerate(tl):
            b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}
            bn_saved = [(m.running_mean.clone(), m.running_var.clone()) for m in bns]
            with torch.autocast(device_type=device.split(":")[0], dtype=amp_dtype, enabled=amp_dtype is not None):
                out = model(b["image"])
            loss, parts = total_loss(out, b, **lw)  # computed in float32
            if not torch.isfinite(loss):
                skipped += 1
                for m, (rm, rv) in zip(bns, bn_saved):  # undo what this forward did to BN statistics
                    m.running_mean.copy_(rm); m.running_var.copy_(rv)
                opt.zero_grad(set_to_none=True)
                if skipped % 10 == 1:
                    print(f"skipped a batch with a non-finite loss (total skipped: {skipped})")
                continue
            scaler.scale(loss / accum).backward()
            if (bi + 1) % accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
                step += 1
                if step % check_every == 0:
                    if _finite_model(model):
                        good = _snapshot(model, opt)
                    else:
                        restores += 1
                        lr_scale[0] *= 0.5
                        _restore(model, opt, good)
                        print(f"weights went non-finite at step {step}: restored the last good copy "
                              f"and halved the learning rate (x{lr_scale[0]:g})")
                        if restores > 5:
                            raise SystemExit("Training keeps going non-finite. Try --set train.amp=false "
                                             "or a lower train.lr, then resume from checkpoints/last.pt.")
            losses.append(float(loss.detach()))
            if bi % int(tcfg.get("log_every", 50)) == 0:
                print(f"ep {ep+1}/{epochs} it {bi}/{len(tl)} loss {np.mean(losses[-50:]):.4f} {parts}")
            if max_steps and step >= int(max_steps):
                break
        if not _finite_model(model):
            restores += 1
            lr_scale[0] *= 0.5
            _restore(model, opt, good)
            print("weights were non-finite at the end of the epoch: restored the last good copy")
        val = validate(model, vl, device, float(cfg["eval"]["threshold"]), amp_dtype,
                       tcfg.get("val_max_batches")) if len(val_ds) else {}
        if zoom_rows:  # photos whole, cards in sections: both count the same
            val["cards_zoom"] = validate_zoom(model, zoom_rows, size, device, float(cfg["eval"]["threshold"]),
                                              amp_dtype, int(tcfg.get("val_batch_size", 4)))
            parts = (val["by_kind"].get("photo", {}), val["cards_zoom"])
            score = _mean([p.get(k) for p in parts for k in ("pixel_f1", "image_auc")])
        else:
            score = _mean([val.get("pixel_f1"), val.get("image_auc")])
        rec = {"epoch": ep + 1, "step": step, "train_loss": float(np.mean(losses)) if losses else None,
               "skipped_batches": skipped, "restores": restores,
               "val": val, "val_score": None if np.isnan(score) else float(score), "seconds": round(time.time() - t0, 1)}
        history.append(rec)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec))
        if not np.isnan(score) and score > best:
            best = float(score)
            save(ck_dir / "best.pt", rec)
        save(ck_dir / "last.pt", rec)
        if max_steps and step >= int(max_steps):
            break
    if best < 0 and history:  # no validation possible: keep the last weights as 'best'
        save(ck_dir / "best.pt", history[-1])
    return {"best_val_score": best if best >= 0 else None, "history": history}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--resume", default=None, help="checkpoint to continue from, e.g. checkpoints/last.pt")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    for kv in a.set:
        k, v = kv.split("=", 1)
        set_by_dots(cfg, k, v)
    if a.resume:
        cfg["train"]["resume"] = a.resume
    run(cfg)


if __name__ == "__main__":
    main()
