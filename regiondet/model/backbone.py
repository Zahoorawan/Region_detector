"""Backbone branch: DINOv2 (Apache 2.0, facebook/dinov2-base) gives one feature per 14x14 patch.

Most of it stays frozen; the last `train_blocks` transformer blocks are fine-tuned.
`tiny_random=True` builds a tiny randomly initialised DINOv2 with no download, for tests.
"""
from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class DinoBackbone(nn.Module):
    def __init__(self, name: str = "facebook/dinov2-base", size: int = 518, train_blocks: int = 2,
                 tiny_random: bool = False):
        super().__init__()
        # transformers can swap in speed-up code from the Hub, and checks its publisher online at every
        # train()/eval() switch: one lost connection then stops a long run. Not needed here.
        os.environ.setdefault("USE_HUB_KERNELS", "NO")
        from transformers import Dinov2Config, Dinov2Model

        if tiny_random:
            conf = Dinov2Config(hidden_size=48, num_hidden_layers=2, num_attention_heads=2, intermediate_size=96,
                                patch_size=14, image_size=size)
            self.model = Dinov2Model(conf)
        else:
            self.model = Dinov2Model.from_pretrained(name)
        self.size = size - size % 14
        self.patch = self.model.config.patch_size
        self.dim = self.model.config.hidden_size
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.set_trainable(train_blocks)

    def set_trainable(self, train_blocks: int):
        for p in self.model.parameters():
            p.requires_grad = False
        layers = self.model.encoder.layer
        n = min(max(train_blocks, 0), len(layers))
        for blk in list(layers)[len(layers) - n:]:
            for p in blk.parameters():
                p.requires_grad = True
        if n > 0:
            for p in self.model.layernorm.parameters():
                p.requires_grad = True

    def forward(self, x: torch.Tensor):
        """x: Bx3xHxW in [0, 1]. Returns (patch features BxCxhxw, cls BxC)."""
        x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False, antialias=True)
        x = (x - self.mean) / self.std
        if any(p.requires_grad for p in self.model.parameters()):
            out = self.model(pixel_values=x).last_hidden_state  # B x (1 + h*w) x C
        else:  # fully frozen: keep no activations for backprop (saves a lot of GPU memory)
            with torch.no_grad():
                out = self.model(pixel_values=x).last_hidden_state
        cls, tokens = out[:, 0], out[:, 1:]
        g = self.size // self.patch
        feats = tokens.transpose(1, 2).reshape(x.shape[0], self.dim, g, g)
        return feats, cls
