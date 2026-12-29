"""Noise branch: sees the fine pixel traces (sensor noise, resampling, JPEG grid) that editing
breaks, at full resolution. Our own code.

  * SRM filters - three fixed high-pass kernels widely used in image forensics
    (Fridrich & Kodovsky's rich models; as used by e.g. RGB-N), applied to each colour channel
  * Bayar constrained convolution - learned high-pass filters whose centre weight is fixed at
    -1 and the rest sum to +1, so they learn to predict a pixel from its neighbours and keep the
    prediction error (the noise), not the picture content
  * a small CNN that turns those noise maps into features at 1/4, 1/8 and 1/16 scale
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def srm_kernels() -> torch.Tensor:
    k1 = torch.tensor([[0, 0, 0, 0, 0], [0, -1, 2, -1, 0], [0, 2, -4, 2, 0], [0, -1, 2, -1, 0], [0, 0, 0, 0, 0]],
                      dtype=torch.float32) / 4.0
    k2 = torch.tensor([[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2], [2, -6, 8, -6, 2],
                       [-1, 2, -2, 2, -1]], dtype=torch.float32) / 12.0
    k3 = torch.tensor([[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 1, -2, 1, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]],
                      dtype=torch.float32) / 2.0
    return torch.stack([k1, k2, k3])  # 3 x 5 x 5


class SRMConv(nn.Module):
    """Fixed (not trained) SRM filters on each of R, G, B -> 9 noise maps."""

    def __init__(self):
        super().__init__()
        k = srm_kernels()
        w = torch.zeros(9, 3, 5, 5)
        for c in range(3):
            for j in range(3):
                w[c * 3 + j, c] = k[j]
        self.register_buffer("weight", w)

    def forward(self, x):
        return F.conv2d(x, self.weight, padding=2)


class BayarConv(nn.Module):
    def __init__(self, in_ch: int = 3, out_ch: int = 3, k: int = 5):
        super().__init__()
        self.k = k
        self.weight = nn.Parameter(torch.randn(out_ch, in_ch, k * k - 1) * 0.01)

    def constrained(self):
        # off-centre weights divided by their sum, so they add up to ~1 (Bayar & Stamm). The sum is
        # kept at least 0.5 away from zero: a sum near zero would blow the filter up and give NaN.
        ssum = self.weight.sum(-1, keepdim=True)
        ssum = torch.where(ssum >= 0, ssum.clamp(min=0.5), ssum.clamp(max=-0.5))
        w = self.weight / ssum
        c = self.k * self.k // 2
        centre = -torch.ones(*w.shape[:2], 1, device=w.device, dtype=w.dtype)
        full = torch.cat([w[..., :c], centre, w[..., c:]], -1)
        return full.view(*w.shape[:2], self.k, self.k)

    def forward(self, x):
        return F.conv2d(x, self.constrained(), padding=self.k // 2)


def _block(cin, cout, stride):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
    )


class NoiseBranch(nn.Module):
    def __init__(self, channels=(32, 64, 128, 256)):
        super().__init__()
        self.srm = SRMConv()
        self.bayar = BayarConv(3, 3)
        c1, c2, c3, c4 = channels
        self.stem = _block(9 + 3 + 3, c1, 2)   # 1/2   (noise maps + the RGB itself)
        self.s2 = _block(c1, c2, 2)            # 1/4
        self.s3 = _block(c2, c3, 2)            # 1/8
        self.s4 = _block(c3, c4, 2)            # 1/16
        self.out_channels = (c2, c3, c4)

    def forward(self, x):
        """x: Bx3xHxW in [0, 1] at full model resolution."""
        x255 = x * 255.0
        noise = torch.cat([self.srm(x255) / 10.0, self.bayar(x255) / 10.0, x - 0.5], 1)
        f1 = self.stem(noise)
        f2 = self.s2(f1)
        f3 = self.s3(f2)
        f4 = self.s4(f3)
        return f2, f3, f4
