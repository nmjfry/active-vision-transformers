"""Run the teacher on the whole scene and standardise its patch features, which are the training target.

The teacher is the backbone of the run, frozen (avit/backbones.py, DINOv3 ViT-B/16 by default). It is run on the scene at
16 px per canvas cell. A 512 px scene (32 x 32 patches) or a 720 px scene (45 x 45) is used as it is. A scene of another size
is first resized by area averaging, as the 1280 px scene is resized to 512 px. A backbone with 14 px patches (DINOv2) is run
at 14 px per cell (448 px for a 512 px scene), so it gives the same G x G map. Each backbone uses its own pixel normalisation
and position encoding (dinov3.py, vit.py).

The teacher returns one feature of width D per patch, in row-major order. This is one per canvas cell: (B, G*G, D). The
target field of the registry entry says which output of the model this is.

The features are standardised per position and channel, as in CanViT. The mean and std are fitted on training scenes of the
frame (fit_stats.py). A loss of 1.0 then means predicting the mean everywhere. A statistics file is for one backbone and one
frame, and it records the backbone ("backbone").
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from . import backbones, dinov3, vit
from .fovea import FRAMES, HALF

TEACH_PX = 512                        # input side of the teacher in the "1280" frame
IN_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IN_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class Teacher:
    """Run the frozen backbone on whole scenes: (B, 3, S, S) uint8 -> (B, G*G, D) float32, D being the backbone width. It runs
    in chunks of 16 scenes under bfloat16 autocast. folder: the weights folder. frame: a fovea.Frame. Its teach_px is the
    input side for a 16 px backbone (None: 512 px, as in the "1280" frame). backbone: the backbone name (None: the default)."""

    def __init__(self, folder, device, frame=None, backbone=None):
        self.bb = backbones.get(backbone)
        if self.bb.family == "dinov3":
            self.net = backbones.load_dinov3(self.bb, folder).to(device).eval().requires_grad_(False)
        else:
            self.net = vit.load(folder, self.bb).to(device).eval().requires_grad_(False)
        self.mean, self.std = torch.tensor(self.bb.mean).view(1, 3, 1, 1), torch.tensor(self.bb.std).view(1, 3, 1, 1)
        self.px = (frame or FRAMES["1280"]).teach_px
        self.side = self.px // 16 * self.bb.patch            # input side of the model: 16 x grid px, or 14 x grid px for DINOv2

    @torch.no_grad()
    def __call__(self, scenes_u8: torch.Tensor, with_cls=False):
        """with_cls: also return the CLS token after the final norm, (B, D) float32, which is the target for the CLS
        read-out. This works with DINOv3 backbones only."""
        x = F.interpolate(scenes_u8.float() / 255.0, size=(self.side, self.side), mode="area")
        if self.mean.device != x.device:                   # moved once, because a copy from the CPU waits for the device
            self.mean, self.std = self.mean.to(x.device), self.std.to(x.device)
        x = (x - self.mean) / self.std
        out, cls = [], []
        for i in range(0, x.shape[0], 16):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
                o = self.net(x[i:i + 16])
            out.append(o["patch"].float())
            if with_cls:
                cls.append(o["cls"].float())
        f = torch.cat(out)
        assert f.shape[1] == (self.px // 16) ** 2, f.shape
        return (f, torch.cat(cls)) if with_cls else f

    @torch.no_grad()
    def box_cls(self, scenes_u8: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
        """Return the CLS token of one box per scene. The teacher is run on the crop of the box at its own resolution.
        scenes: (B, 3, S, S) uint8. boxes: (B, 4) long, x0, y0, x1, y1 in scene px. The boxes must be squares inside the
        scene, all with the same side, which is a multiple of 16 px. Returns (B, D) float32. This is the target for the boxes
        of the CLS read-out (canvas.ClsReadout)."""
        side = int(boxes[0, 2] - boxes[0, 0])
        assert side % 16 == 0 and side > 0 and bool(((boxes[:, 2] - boxes[:, 0] == side) & (boxes[:, 3] - boxes[:, 1] == side)).all()), \
            "box_cls: squares of one side, a multiple of 16 px"
        x = torch.stack([scenes_u8[b, :, int(boxes[b, 1]):int(boxes[b, 1]) + side, int(boxes[b, 0]):int(boxes[b, 0]) + side]
                         for b in range(scenes_u8.shape[0])]).float() / 255.0
        assert x.shape[-2:] == (side, side), "box_cls: a box reaches outside the scene"
        x = (x - self.mean.to(x.device)) / self.std.to(x.device)
        cls = []
        for i in range(0, x.shape[0], 32):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
                cls.append(self.net(x[i:i + 32])["cls"].float())
        return torch.cat(cls)


class Standardiser:
    """Standardise features per position and channel, (t - mean) / std, and invert this. stats: a statistics file or its
    contents, {"mean": (G*G, D), "std": (G*G, D), "backbone": name}. backbone: the backbone name of the run. Statistics that
    were fitted for another backbone are refused."""

    def __init__(self, stats, device, backbone=None):
        st = torch.load(stats, map_location=device) if not isinstance(stats, dict) else stats
        if backbone is not None:
            backbones.check_stats(st, backbones.get(backbone), stats if isinstance(stats, str) else "the statistics")
        self.mean, self.std = st["mean"].to(device), st["std"].to(device)

    def __call__(self, t):
        return (t - self.mean) / self.std

    def invert(self, t):
        return t * self.std + self.mean


def pool_teacher(t, fov, fix):
    """Pool the teacher features over the box of each token: (B, G*G, D) standardised features -> (B, N, D). A token gets
    the mean of the teacher patches inside its box, or the patch it lies in if the box is smaller than a patch. A token
    outside the scene gets 0. A Glimpser without an encoder uses these as its tokens (oracle tokens, see encoder.py)."""
    B = t.shape[0]
    G, P = fov.frame.grid, fov.frame.cell
    m = t.view(B, G, G, -1).permute(0, 3, 1, 2)
    I = F.pad(m, (1, 0, 1, 0)).cumsum(-1).cumsum(-2).flatten(2)                       # (B, D, (G+1)^2)
    x0 = fix[:, None, :] - HALF + fov.corner[None]
    x1 = x0 + fov.size[None, :, None]
    i0 = torch.div(x0, P, rounding_mode="floor").clamp(0, G)
    i1 = torch.div(x1 + P - 1, P, rounding_mode="floor").clamp(0, G)
    i1 = torch.maximum(i1, (i0 + 1).clamp(max=G)); i0 = torch.minimum(i0, i1 - 1).clamp(min=0)
    W1 = G + 1
    idx = lambda yy, xx: (yy * W1 + xx)[:, None, :].expand(-1, I.shape[1], -1)
    s = (I.gather(2, idx(i1[..., 1], i1[..., 0])) - I.gather(2, idx(i0[..., 1], i1[..., 0]))
         - I.gather(2, idx(i1[..., 1], i0[..., 0])) + I.gather(2, idx(i0[..., 1], i0[..., 0])))
    n = ((i1[..., 0] - i0[..., 0]) * (i1[..., 1] - i0[..., 1])).clamp(min=1).float()
    return (s / n[:, None, :]).transpose(1, 2) * fov.valid(fix)[..., None]
