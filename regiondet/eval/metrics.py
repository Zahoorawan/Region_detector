"""Metrics.

Pixel level (edited images only, per image then averaged - the usual way in forgery
localisation papers): F1 and IoU of the thresholded heatmap against the true mask.
Clean images: false-alarm pixel rate (share of pixels flagged on an untouched photo).
Image level: ROC AUC and accuracy of the 'edited' score at the threshold.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def pixel_f1_iou(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray | None = None):
    p, g = pred > 0.5, gt > 0.5
    if valid is not None:
        v = valid > 0.5
        p, g = p & v, g & v
    tp = np.logical_and(p, g).sum()
    fp = np.logical_and(p, ~g).sum()
    fn = np.logical_and(~p, g).sum()
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    iou = tp / max(tp + fp + fn, 1)
    return float(f1), float(iou)


class MetricAccumulator:
    def __init__(self, threshold: float = 0.5):
        self.t = threshold
        self.f1, self.iou, self.fa, self.scores, self.labels, self.groups = [], [], [], [], [], []

    def add(self, prob_map: np.ndarray, gt: np.ndarray, valid: np.ndarray, score: float, label: int, group: str = ""):
        if not np.isfinite(score):
            score = 0.5  # a broken prediction counts as 'unsure', never crashes the report
        prob_map = np.nan_to_num(prob_map, nan=0.0)
        pred = (prob_map >= self.t).astype(np.float32)
        if label == 1 and gt.sum() > 0:
            f1, iou = pixel_f1_iou(pred, gt, valid)
            self.f1.append(f1); self.iou.append(iou)
        elif label == 0:
            v = valid > 0.5
            self.fa.append(float(pred[v].mean()) if v.any() else 0.0)
        self.scores.append(float(score)); self.labels.append(int(label)); self.groups.append(group)

    def summary(self) -> dict:
        s, y = np.array(self.scores), np.array(self.labels)
        out = {
            "n_images": int(len(y)), "n_edited": int(y.sum()), "n_clean": int((1 - y).sum()) if len(y) else 0,
            "pixel_f1": float(np.mean(self.f1)) if self.f1 else None,
            "pixel_iou": float(np.mean(self.iou)) if self.iou else None,
            "clean_false_alarm_pixels": float(np.mean(self.fa)) if self.fa else None,
            "image_accuracy": float(((s >= self.t) == y).mean()) if len(y) else None,
            "image_auc": float(roc_auc_score(y, s)) if len(set(y.tolist())) == 2 else None,
        }
        if len(y) and (y == 0).any():
            out["image_false_alarm_rate"] = float((s[y == 0] >= self.t).mean())
        if len(y) and (y == 1).any():
            out["image_recall"] = float((s[y == 1] >= self.t).mean())
        return out
