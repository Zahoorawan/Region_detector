"""The hybrid edit-region detector.

  photo --+--> DINOv2 backbone (what is in the picture, at 1/14)  --+
          |                                                          +--> decoder --> mask (full size)
          +--> noise branch (pixel traces, at 1/4, 1/8, 1/16) ------+            \
                                                                                   +--> image score
Two outputs: a per-pixel 'edited' logit map and one 'this photo was edited' logit.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import DinoBackbone
from .decoder import FusionDecoder
from .noise_branch import NoiseBranch


class HybridDetector(nn.Module):
    def __init__(self, backbone: str = "facebook/dinov2-base", backbone_size: int = 518, train_blocks: int = 2,
                 noise_channels=(32, 64, 128, 256), decoder_dim: int = 128, tiny_random: bool = False,
                 use_backbone: bool = True, use_noise: bool = True):
        super().__init__()
        assert use_backbone or use_noise
        self.use_backbone, self.use_noise = use_backbone, use_noise
        in_ch = []
        if use_noise:
            self.noise = NoiseBranch(tuple(noise_channels))
            in_ch += list(self.noise.out_channels)
        if use_backbone:
            self.backbone = DinoBackbone(backbone, backbone_size, train_blocks, tiny_random)
            in_ch.append(self.backbone.dim)
        self.decoder = FusionDecoder(in_ch, decoder_dim)
        cls_dim = self.backbone.dim if use_backbone else 0
        self.score_head = nn.Sequential(nn.Linear(decoder_dim * 2 + cls_dim + 1, 128), nn.ReLU(inplace=True),
                                        nn.Dropout(0.1), nn.Linear(128, 1))

    def forward(self, x: torch.Tensor):
        """x: Bx3xSxS in [0, 1]. Returns dict(mask_logits Bx1xSxS, image_logit B)."""
        feats, cls = [], None
        if self.use_noise:
            feats += list(self.noise(x))
        if self.use_backbone:
            bf, cls = self.backbone(x)
            if feats:
                bf = F.interpolate(bf, size=feats[-1].shape[-2:], mode="bilinear", align_corners=False)
            else:
                bf = F.interpolate(bf, size=(x.shape[-2] // 4, x.shape[-1] // 4), mode="bilinear", align_corners=False)
            feats.append(bf)
        logits_q, fused = self.decoder(feats)
        mask_logits = F.interpolate(logits_q, size=x.shape[-2:], mode="bilinear", align_corners=False)
        flat = logits_q.flatten(1)
        k = max(1, flat.shape[1] // 100)  # mean of the top 1% pixel logits
        topk = flat.topk(k, dim=1).values.mean(1, keepdim=True)
        pooled = [fused.mean((2, 3)), fused.amax((2, 3))]
        if cls is not None:
            pooled.append(cls)
        image_logit = self.score_head(torch.cat(pooled + [topk], 1)).squeeze(1) + topk.squeeze(1)
        return {"mask_logits": mask_logits, "image_logit": image_logit}

    def param_groups(self, lr: float, backbone_lr: float, weight_decay: float = 0.01):
        bb, rest = [], []
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            (bb if n.startswith("backbone.") else rest).append(p)
        groups = [{"params": rest, "lr": lr, "weight_decay": weight_decay}]
        if bb:
            groups.append({"params": bb, "lr": backbone_lr, "weight_decay": weight_decay})
        return groups


def build_model(mcfg: dict) -> HybridDetector:
    return HybridDetector(
        backbone=mcfg.get("backbone", "facebook/dinov2-base"),
        backbone_size=int(mcfg.get("backbone_size", 518)),
        train_blocks=int(mcfg.get("train_blocks", 2)),
        noise_channels=tuple(mcfg.get("noise_channels", (32, 64, 128, 256))),
        decoder_dim=int(mcfg.get("decoder_dim", 128)),
        tiny_random=bool(mcfg.get("tiny_random", False)),
        use_backbone=bool(mcfg.get("use_backbone", True)),
        use_noise=bool(mcfg.get("use_noise", True)),
    )


def save_checkpoint(model: HybridDetector, cfg: dict, path, extra: dict | None = None, state: dict | None = None):
    """Save weights + settings. Refuses to write non-finite (NaN/inf) weights, so a good
    checkpoint is never replaced by a broken one. Written to a temp file first."""
    from pathlib import Path
    path = Path(path)
    sd = model.state_dict()
    if not all(torch.isfinite(v).all() for v in sd.values() if v.is_floating_point()):
        print(f"NOT saving {path.name}: the weights contain NaN/inf")
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"state_dict": sd, "model_cfg": cfg["model"], "image_size": cfg["image_size"],
                "extra": extra or {}, **(state or {})}, tmp)
    tmp.replace(path)
    return True


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    mcfg = dict(ck["model_cfg"])
    model = build_model(mcfg)
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    return model, ck
