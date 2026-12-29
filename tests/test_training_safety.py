"""Training survives NaN batches, never saves broken weights, and resumes from a checkpoint."""
import copy
import json

import torch

from regiondet.model.hybrid import build_model, save_checkpoint
from regiondet.model.noise_branch import BayarConv
from regiondet.train import train as train_mod
from regiondet.utils.config import resolve


def test_bayar_stays_finite_when_weights_sum_to_zero():
    b = BayarConv()
    with torch.no_grad():
        b.weight.zero_()
        b.weight[..., 0] = 1e-9
        b.weight[..., 1] = -1e-9
    k = b.constrained()
    assert torch.isfinite(k).all() and k.abs().max() <= 1.0 + 1e-6


def test_never_saves_nan_weights(tmp_path, smoke_cfg):
    m = build_model(smoke_cfg["model"])
    assert save_checkpoint(m, smoke_cfg, tmp_path / "ok.pt") is True
    with torch.no_grad():
        next(m.parameters()).fill_(float("nan"))
    assert save_checkpoint(m, smoke_cfg, tmp_path / "ok.pt") is False
    ck = torch.load(tmp_path / "ok.pt", weights_only=False)
    assert all(torch.isfinite(v).all() for v in ck["state_dict"].values() if v.is_floating_point())


def test_nan_batches_skipped_and_resume(smoke_cfg, built, monkeypatch):
    cfg = copy.deepcopy(smoke_cfg)
    cfg["train"]["epochs"] = 1
    real_loss = train_mod.total_loss
    calls = {"n": 0}

    def flaky_loss(out, batch, **kw):  # every 3rd batch gives NaN, as fp16 overflow would
        calls["n"] += 1
        loss, parts = real_loss(out, batch, **kw)
        return (loss * float("nan"), parts) if calls["n"] % 3 == 0 else (loss, parts)

    monkeypatch.setattr(train_mod, "total_loss", flaky_loss)
    res = train_mod.run(cfg)
    rec = res["history"][-1]
    assert rec["skipped_batches"] >= 1 and rec["train_loss"] is not None
    last = resolve(cfg["paths"]["checkpoints"]) / "last.pt"
    ck = torch.load(last, weights_only=False)
    assert ck["extra"]["epoch"] == 1 and "optimizer" in ck
    assert all(torch.isfinite(v).all() for v in ck["state_dict"].values() if v.is_floating_point())

    monkeypatch.setattr(train_mod, "total_loss", real_loss)
    cfg2 = copy.deepcopy(cfg)
    cfg2["train"]["epochs"] = 2
    cfg2["train"]["resume"] = str(last)
    res2 = train_mod.run(cfg2)
    assert [h["epoch"] for h in res2["history"]] == [2]  # carried on from epoch 2, not from 1
    assert res2["history"][0]["step"] > rec["step"]

    # an old-style checkpoint (weights only, like the ones saved before this change) also resumes
    old = {"state_dict": ck["state_dict"], "model_cfg": ck["model_cfg"], "image_size": ck["image_size"],
           "extra": {"epoch": 1, "step": rec["step"], "val_score": 0.5}}
    oldp = last.with_name("old.pt")
    torch.save(old, oldp)
    cfg3 = copy.deepcopy(cfg2)
    cfg3["train"]["resume"] = str(oldp)
    assert [h["epoch"] for h in train_mod.run(cfg3)["history"]] == [2]


def test_snapshot_restore_brings_back_good_weights(smoke_cfg):
    m = build_model(smoke_cfg["model"])
    opt = torch.optim.AdamW(m.param_groups(1e-3, 1e-4))
    out = m(torch.rand(2, 3, 64, 64)); out["image_logit"].sum().backward(); opt.step()
    snap = train_mod._snapshot(m, opt)
    with torch.no_grad():
        for p in m.parameters():
            if p.requires_grad:
                p.fill_(float("nan"))
    assert not train_mod._finite_model(m)
    train_mod._restore(m, opt, snap)
    assert train_mod._finite_model(m)
