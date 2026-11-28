"""Metric depth head on DINOv3 ViT-B/16 patch features, trained on NYUv2 (for the com_glance experiment).

Input:  raw DINOv3 ViT-B/16 patch features (the output after DINOv3's final norm, NOT standardised), (B, G, G, 768), for any
        grid G. Checked at G = 45 (a 720 px scene) and G = 32 (a 512 px scene). A canvas model's predicted features in
        DINOv3's raw space (avit's Model.run(...)["features"], standardised=False, the default) go in as they are.
Output: log depth in metres at 4G x 4G (180 x 180 for G = 45, 128 x 128 for G = 32); depth = exp of it.

    import sys; sys.path.insert(0, "experiments/shared")      # the folder of this file
    import depth_head
    head = depth_head.load()                                  # depth_head.pt beside this file or in $EXPERIMENTS_WORK/shared/, on the CPU
    d = depth_head.predict(head, feats)                       # (B, 4G, 4G) metres
    d480 = depth_head.predict(head, feats, out_px=480)        # resized (bilinear on log depth) to 480 x 480

See README.md for the training data, the quality and the caveats.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent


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
    def __init__(self, cin, cout):
        super().__init__()
        self.a, self.b = nn.Conv2d(cin, cout, 3, padding=1), nn.Conv2d(cout, cout, 3, padding=1)
        self.na, self.nb = gn(cout), gn(cout)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return F.gelu(self.nb(self.b(F.gelu(self.na(self.a(x))))))


class MetricDepthHead(nn.Module):
    """A per-channel standardisation (fixed, stored), a 1 x 1 convolution to 128 channels, 4 residual blocks of dilated 3 x 3
    convolutions (dilations 1, 2, 4, 1) on the feature grid, two x2 upsampling steps, a 3 x 3 convolution to 1 channel,
    plus log(2.5)."""

    def __init__(self, width=128, dils=(1, 2, 4, 1), log_d0=math.log(2.5)):
        super().__init__()
        self.register_buffer("mu", torch.zeros(768))
        self.register_buffer("sd", torch.ones(768))
        self.inp = nn.Sequential(nn.Conv2d(768, width, 1), gn(width), nn.GELU())
        self.blocks = nn.Sequential(*[Block(width, d) for d in dils])
        self.up = nn.Sequential(Up(width, width // 2), Up(width // 2, width // 4))
        self.out = nn.Conv2d(width // 4, 1, 3, padding=1)
        self.log_d0 = log_d0

    def forward(self, f):
        """(B, G, G, 768) raw features -> (B, 4G, 4G) log depth in metres."""
        x = ((f - self.mu) / self.sd).permute(0, 3, 1, 2)
        return self.out(self.up(self.blocks(self.inp(x))))[:, 0] + self.log_d0


def load(path=None, device="cpu"):
    """The head from path; by default depth_head.pt beside this file, or, where it is not there (the weights are not in the
    repository), in $EXPERIMENTS_WORK/shared/ (paths.py)."""
    if path is None:
        path = HERE / "depth_head.pt"
        if not path.exists():
            import sys
            if str(HERE) not in sys.path:
                sys.path.insert(0, str(HERE))
            import paths
            path = paths.work("shared", "depth_head.pt")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = MetricDepthHead(**ck["depth"]["cfg"])
    m.load_state_dict(ck["depth"]["state"])
    return m.to(device).eval()


@torch.no_grad()
def predict(head, feats, out_px=None):
    """feats (B, G, G, 768) or (G, G, 768) raw DINOv3-space features -> (B, 4G, 4G) depth in metres, or (B, out_px, out_px)
    (bilinear on log depth, align_corners=False)."""
    f = torch.as_tensor(feats).float()
    f = f[None] if f.dim() == 3 else f
    p = next(head.parameters())
    lg = head(f.to(p.device, p.dtype)).float()
    if out_px is not None:
        lg = F.interpolate(lg[:, None], size=(out_px, out_px), mode="bilinear", align_corners=False)[:, 0]
    return torch.exp(lg)
