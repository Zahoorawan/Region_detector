"""Losses: pixel BCE + Dice on the mask (padding ignored), BCE on the image score."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def mask_loss(logits, target, valid, pos_weight: float = 3.0):
    pw = torch.tensor(pos_weight, device=logits.device, dtype=logits.dtype)
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pw, reduction="none")
    bce = (bce * valid).sum() / valid.sum().clamp_min(1)
    # Dice only on images that have an edit (Dice of an empty mask says nothing useful)
    prob = torch.sigmoid(logits) * valid
    has = (target.flatten(1).sum(1) > 0)
    if has.any():
        p, t = prob.flatten(1)[has], target.flatten(1)[has]
        dice = 1 - (2 * (p * t).sum(1) + 1) / (p.sum(1) + t.sum(1) + 1)
        dice = dice.mean()
    else:
        dice = logits.sum() * 0
    return bce, dice


def total_loss(out, batch, w_mask=1.0, w_dice=1.0, w_image=0.5, pos_weight=3.0):
    bce, dice = mask_loss(out["mask_logits"].float(), batch["mask"], batch["valid"], pos_weight)
    img = F.binary_cross_entropy_with_logits(out["image_logit"].float(), batch["label"])
    loss = w_mask * bce + w_dice * dice + w_image * img
    return loss, {"bce": round(float(bce.detach()), 4), "dice": round(float(dice.detach()), 4), "image": round(float(img.detach()), 4)}
