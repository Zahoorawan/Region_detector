"""SegFormer-style all-MLP decoder (our own code): project every feature map to one width,
upsample them all to 1/4 scale, concatenate, fuse, and predict one mask logit per pixel."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FusionDecoder(nn.Module):
    def __init__(self, in_channels: list[int], dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.proj = nn.ModuleList([nn.Sequential(nn.Conv2d(c, dim, 1), nn.BatchNorm2d(dim), nn.ReLU(inplace=True))
                                   for c in in_channels])
        self.fuse = nn.Sequential(
            nn.Conv2d(dim * len(in_channels), dim, 1, bias=False), nn.BatchNorm2d(dim), nn.ReLU(inplace=True),
            nn.Conv2d(dim, dim, 3, 1, 1, bias=False), nn.BatchNorm2d(dim), nn.ReLU(inplace=True),
        )
        self.drop = nn.Dropout2d(dropout)
        self.head = nn.Conv2d(dim, 1, 1)
        self.dim = dim

    def forward(self, feats: list[torch.Tensor]):
        target = feats[0].shape[-2:]  # the 1/4-scale map comes first
        ups = [F.interpolate(p(f), size=target, mode="bilinear", align_corners=False) if f.shape[-2:] != target
               else p(f) for p, f in zip(self.proj, feats)]
        fused = self.fuse(torch.cat(ups, 1))
        return self.head(self.drop(fused)), fused
