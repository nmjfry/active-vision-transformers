"""Two small decoders on DINOv3 ViT-B/16 patch features (G x G x 768), for the teaser viewer.

Both are trained on DINOv3's own features of whole scenes (extract.py), never on the canvas model's predictions, so that
applied to the model's predicted features they show how close those features are to DINOv3's.

DepthHead: features -> relative disparity at 4G x 4G (Depth Anything V2 Small's, up to scale and shift).
MaskHead:  features and one point (x, y in [0, 1] of the scene) -> mask logits at 4G x 4G for the object at the point.

Both start with a fixed per-channel standardisation of the features (fitted on the training features, stored with the
weights), a 1 x 1 convolution to `width` channels, residual blocks of dilated 3 x 3 convolutions at the feature grid, and
two x2 upsampling steps. MaskHead also gets the point: the features sampled at it (q), each cell's cosine similarity with q,
a Gaussian bump around the point and each cell's offset from it, and the features modulated by a linear map of q.
"""
from __future__ import annotations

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


class DepthHead(Head):
    def __init__(self, width=128, dils=(1, 2, 4, 1)):
        super().__init__(768, width, dils)

    def forward(self, f):
        """(B, G, G, 768) -> (B, 4G, 4G) relative disparity (larger is nearer), up to scale and shift."""
        return self.out(self.up(self.blocks(self.inp(self.norm(f)))))[:, 0]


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


def normalise_disp(d, eps=1e-6):
    """Scale and shift invariance (as MiDaS): each map minus its median, over its mean absolute deviation. d (B, H, W)."""
    flat = d.flatten(1)
    med = flat.median(1).values[:, None, None]
    mad = (d - med).abs().flatten(1).mean(1)[:, None, None]
    return (d - med) / (mad + eps)


def load_heads(paths, device="cpu"):
    """{"depth": DepthHead, "mask": MaskHead} from one or more files saved by train_decoders.py."""
    out = {}
    for path in ([paths] if isinstance(paths, (str, bytes)) or hasattr(paths, "is_file") else paths):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        for k, cls in (("depth", DepthHead), ("mask", MaskHead)):
            if k in ck:
                m = cls(**ck[k]["cfg"])
                m.load_state_dict(ck[k]["state"])
                out[k] = m.to(device).eval()
    return out
