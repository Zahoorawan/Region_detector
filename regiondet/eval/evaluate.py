"""Evaluate a checkpoint on the test split: pixel F1/IoU, image AUC/accuracy, split by
photos vs ID cards and by edit type, and the robustness tests (JPEG 90/70/50, resize,
chat-app compression). Writes results/eval_<name>.json and .md with date and model info.

Run: python -m regiondet.eval.evaluate --checkpoint checkpoints/best.pt
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from ..augment.degrade import ROBUSTNESS_TESTS
from ..data.dataset import letterbox, load_rows
from ..infer.zoom import zoom_predict
from ..model.hybrid import load_checkpoint
from ..utils.config import amp_dtype_for, load_config, resolve, set_by_dots
from ..utils.io import load_mask, load_rgb
from .metrics import MetricAccumulator


@torch.no_grad()
def predict_batch(model, imgs, device, amp_dtype=None):
    x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).float().div(255).to(device)
    with torch.autocast(device_type=device.split(":")[0], dtype=amp_dtype, enabled=amp_dtype is not None):
        out = model(x)
    return (torch.sigmoid(out["mask_logits"].float()).cpu().numpy()[:, 0],
            torch.sigmoid(out["image_logit"].float()).cpu().numpy())


def evaluate(cfg, checkpoint, split="test", tests=None, max_images=None, batch_size=8, name=None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_checkpoint(checkpoint, device)
    size = int(ck.get("image_size", cfg["image_size"]))
    amp = amp_dtype_for(device)
    card_settings = ck.get("card_settings")  # set by calibrate_cards.py: cards are checked in sections
    mans = [resolve(cfg["paths"][k]) / "manifest.jsonl" for k in cfg["train"].get("datasets", ["dataset", "idcards"])]
    rows = load_rows(mans, split)
    if max_images:
        rows = rows[: int(max_images)]
    tests = tests or list(cfg["eval"].get("robustness", ROBUSTNESS_TESTS))
    thr = float(cfg["eval"]["threshold"])
    results = {}
    for tname in tests:
        fn = ROBUSTNESS_TESTS[tname]
        overall = MetricAccumulator(thr)
        by_kind, by_edit = defaultdict(lambda: MetricAccumulator(thr)), defaultdict(lambda: MetricAccumulator(thr))
        for i in range(0, len(rows), batch_size):
            chunk = rows[i:i + batch_size]
            imgs, masks, valids, zoomed = [], [], [], {}
            for r in chunk:
                root = Path(r["_root"])
                img = load_rgb(root / r["image"])
                m = load_mask(root / r["mask"] if r.get("mask") else None, img.shape[:2])
                img, m = fn(img, m)
                if card_settings and r.get("kind") == "idcard":
                    heat, s = zoom_predict(model, img, size, device, amp, card_settings, batch_size)
                    zoomed[len(imgs)] = (letterbox(img, heat, size)[1], s)
                img, m, v = letterbox(img, m, size)
                imgs.append(img); masks.append(m); valids.append(v)
            probs, scores = predict_batch(model, imgs, device, amp)
            for j, (p, s) in zoomed.items():
                probs[j], scores[j] = p, s
            for r, p, m, v, s in zip(chunk, probs, masks, valids, scores):
                for acc in (overall, by_kind[r.get("kind", "photo")], by_edit[r.get("edit_type", "none")]):
                    acc.add(p, m, v, s, int(r["label"]))
        results[tname] = {"all": overall.summary(),
                          "by_kind": {k: a.summary() for k, a in by_kind.items()},
                          "by_edit": {k: a.summary() for k, a in by_edit.items()}}
        a = results[tname]["all"]
        print(f"[{tname}] n={a['n_images']} pixel F1={a['pixel_f1']} IoU={a['pixel_iou']} "
              f"AUC={a['image_auc']} acc={a['image_accuracy']}")
    meta = {"date_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "checkpoint": str(checkpoint),
            "split": split, "n_rows": len(rows), "threshold": thr, "model_cfg": ck.get("model_cfg"),
            "train_info": ck.get("extra"), "device": device, "card_settings": card_settings}
    out = {"meta": meta, "results": results}
    res_dir = resolve(cfg["paths"]["results"])
    res_dir.mkdir(parents=True, exist_ok=True)
    name = name or f"eval_{split}"
    (res_dir / f"{name}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (res_dir / f"{name}.md").write_text(to_markdown(out), encoding="utf-8")
    print("saved", res_dir / f"{name}.json")
    return out


def _f(v):
    return "-" if v is None else f"{v:.3f}"


def to_markdown(out) -> str:
    m = out["meta"]
    lines = [f"# Evaluation ({m['split']} split)", "",
             f"Date (UTC): {m['date_utc']}  ", f"Checkpoint: `{m['checkpoint']}`  ",
             f"Images: {m['n_rows']}  Threshold: {m['threshold']}", "",
             "| Test | Pixel F1 | Pixel IoU | Image AUC | Image acc | False alarms (clean) |",
             "|---|---|---|---|---|---|"]
    for t, r in out["results"].items():
        a = r["all"]
        lines.append(f"| {t} | {_f(a['pixel_f1'])} | {_f(a['pixel_iou'])} | {_f(a['image_auc'])} | "
                     f"{_f(a['image_accuracy'])} | {_f(a.get('image_false_alarm_rate'))} |")
    first = next(iter(out["results"].values()))
    for title, key in (("By kind", "by_kind"), ("By edit type", "by_edit")):
        lines += ["", f"## {title} (first test: no extra damage)", "", "| Group | n | Pixel F1 | Image acc |", "|---|---|---|---|"]
        for g, a in sorted(first[key].items()):
            lines.append(f"| {g} | {a['n_images']} | {_f(a['pixel_f1'])} | {_f(a['image_accuracy'])} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--tests", nargs="*", default=None, help=f"subset of {list(ROBUSTNESS_TESTS)}")
    ap.add_argument("--max-images", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    for kv in a.set:
        k, v = kv.split("=", 1)
        set_by_dots(cfg, k, v)
    ck = a.checkpoint or resolve(cfg["paths"]["checkpoints"]) / "best.pt"
    evaluate(cfg, ck, a.split, a.tests, a.max_images, a.batch_size)


if __name__ == "__main__":
    main()
