"""Decoders on DINOv3 ViT-B/16 patch features (B, G, G, 768), raw (not standardised), for any grid G (45 at 720 px, 32 at
512 px). Both are small fully convolutional heads, so one set of weights serves every grid.

MetricDepthHead: features -> log metric depth (metres) at 4G x 4G. Trained on NYUv2 (train_heads.py).
MaskHead:        features and one point (x, y in [0, 1] of the scene) -> mask logits at 4G x 4G for the object at the point.
                 The architecture of the teaser viewer's MaskHead (teaser3d_copy/decoders.py, a copy of the viewer's),
                 unchanged, so its weights load.

Both begin with a fixed per-channel standardisation of the features (mu, sd: fitted on the training features, stored with
the weights), a 1 x 1 convolution to `width` channels, residual blocks of dilated 3 x 3 convolutions on the feature grid,
and two x2 upsampling steps (bilinear, then two 3 x 3 convolutions).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def gn(c):
    return nn.GroupNorm(8, c)


class Block(nn.Module):
    def __init__(self, c, dil):
        super().__init__()
        self.a = nn.Conv2d(c, c, 3, padding=dil, dilation=dil)
        self.b = nn.Conv2d(c, c, 3, padding=1)
        self.na, self.nb = gn(c), gn(c)

    def forward(self, x):
        return F.gelu(x + self.nb(self.b(F.gelu(self.na(self.a(x))))))


class Up(nn.Module):
    """x2 bilinear upsampling, then two 3 x 3 convolutions."""
    def __init__(self, cin, cout):
        super().__init__()
        self.a, self.b = nn.Conv2d(cin, cout, 3, padding=1), nn.Conv2d(cout, cout, 3, padding=1)
        self.na, self.nb = gn(cout), gn(cout)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return F.gelu(self.nb(self.b(F.gelu(self.na(self.a(x))))))


class Head(nn.Module):
    def __init__(self, cin, width, dils):
        super().__init__()
        self.register_buffer("mu", torch.zeros(768))
        self.register_buffer("sd", torch.ones(768))
        self.inp = nn.Sequential(nn.Conv2d(cin, width, 1), gn(width), nn.GELU())
        self.blocks = nn.Sequential(*[Block(width, d) for d in dils])
        self.up = nn.Sequential(Up(width, width // 2), Up(width // 2, width // 4))
        self.out = nn.Conv2d(width // 4, 1, 3, padding=1)

    def norm(self, f):
        """(B, G, G, 768) raw DINOv3 features -> (B, 768, G, G) standardised per channel."""
        return ((f - self.mu) / self.sd).permute(0, 3, 1, 2)


class MetricDepthHead(Head):
    def __init__(self, width=128, dils=(1, 2, 4, 1), log_d0=math.log(2.5)):
        super().__init__(768, width, dils)
        self.log_d0 = log_d0

    def forward(self, f):
        """(B, G, G, 768) raw features -> (B, 4G, 4G) log depth in metres (depth = exp of it)."""
        return self.out(self.up(self.blocks(self.inp(self.norm(f)))))[:, 0] + self.log_d0


class MaskHead(Head):
    def __init__(self, width=128, dils=(1, 2, 4, 8, 1), sigma=1.5):
        super().__init__(768, width, dils)
        self.sigma = sigma
        self.stem = nn.Sequential(nn.Conv2d(768, width, 1), gn(width), nn.GELU())
        self.film = nn.Linear(width, width)
        self.inp = nn.Sequential(nn.Conv2d(2 * width + 4, width, 1), gn(width), nn.GELU())

    def forward(self, f, pt):
        """f (B, G, G, 768) raw features; pt (B, 2) the point, x and y in [0, 1] of the scene -> (B, 4G, 4G) mask logits."""
        x = self.stem(self.norm(f))                                                     # (B, W, G, G)
        B, W, G, _ = x.shape
        q = F.grid_sample(x, (pt * 2 - 1)[:, None, None, :].to(x.dtype), align_corners=False)[:, :, 0, 0]   # (B, W)
        sim = F.cosine_similarity(x, q[:, :, None, None], dim=1)[:, None]               # (B, 1, G, G)
        c = (torch.arange(G, device=x.device, dtype=x.dtype) + 0.5) / G
        dx = (c[None, None, None, :] - pt[:, 0, None, None, None].to(x.dtype)) * G      # cells
        dy = (c[None, None, :, None] - pt[:, 1, None, None, None].to(x.dtype)) * G
        dx, dy = dx.expand(B, 1, G, G), dy.expand(B, 1, G, G)
        bump = torch.exp(-(dx ** 2 + dy ** 2) / (2 * self.sigma ** 2))
        h = torch.cat([x, x * self.film(q)[:, :, None, None], sim, bump, dx / 8, dy / 8], 1)
        return self.out(self.up(self.blocks(self.inp(h))))[:, 0]


def load_head(path, kind, device="cpu"):
    """A head saved by train_heads.py ({kind: {"cfg", "state", ...}}), or the teaser's head_mask.pt (kind "mask")."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cls = {"depth": MetricDepthHead, "mask": MaskHead}[kind]
    m = cls(**ck[kind]["cfg"])
    m.load_state_dict(ck[kind]["state"])
    return m.to(device).eval()


def to_px(x, side, mode="bilinear"):
    """(B, H, W) map -> (B, side, side), bilinear (align_corners=False)."""
    return F.interpolate(x[:, None].float(), size=(side, side), mode=mode, align_corners=False)[:, 0]
