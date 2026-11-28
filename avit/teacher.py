"""The target: DINOv3 ViT-B/16's patch features of the whole scene, standardised.

DINOv3 sees the scene at 16 x grid px (fovea.py, "Frames"): the 512 px crop as it is (32 x 32 patches), the 720 px scene as it
is (45 x 45), or the first model's 1280 px scene area-downsampled to 512 px (32 x 32). It returns one 768-value feature per
patch, row-major, one per canvas cell. Each feature is standardised per position and channel with a mean and std fitted on
training scenes of the frame (fit_stats.py; as CanViT's standardiser). A loss of 1.0 is that of predicting the mean
everywhere.

Other backbones (avit/backbones.py): Teacher(..., backbone=NAME) is that model, frozen, on the scene at
16 x grid px with its own normalisation and its own way of placing the patches (its RoPE, or its position table resized to the
grid by its own method; vit.py), and the target is the output its entry names (entry.target): (B, G*G, D). The statistics are
then that backbone's, fitted per frame (fit_stats.py --backbone), and record it ("backbone"). A model with 14 px patches
(DINOv2) sees the scene at 14 x grid px (448 px for the 512 px crop), area-downsampled from the scene like the others, so its
map has the same G x G cells.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from . import backbones, dinov3, vit
from .fovea import FRAMES, HALF

TEACH_PX = 512                        # the "1280" frame's
IN_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IN_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class Teacher:
    """Frozen DINOv3 on whole scenes: (B, 3, S, S) uint8 -> (B, G*G, 768) float32, in chunks of 16 scenes under bf16. frame:
    DINOv3's input side is frame.teach_px (default the "1280" frame's 512 px). backbone: another backbone's name (module
    docstring), its weights in folder; D is then its width."""

    def __init__(self, folder, device, frame=None, backbone=None):
        self.bb = backbones.get(backbone)
        if self.bb.family == "dinov3":
            self.net = backbones.load_dinov3(self.bb, folder).to(device).eval().requires_grad_(False)
        else:
            self.net = vit.load(folder, self.bb).to(device).eval().requires_grad_(False)
        self.mean, self.std = torch.tensor(self.bb.mean).view(1, 3, 1, 1), torch.tensor(self.bb.std).view(1, 3, 1, 1)
        self.px = (frame or FRAMES["1280"]).teach_px
        self.side = self.px // 16 * self.bb.patch            # the model's input: 16 x grid px, or 14 x grid for DINOv2

    @torch.no_grad()
    def __call__(self, scenes_u8: torch.Tensor, with_cls=False):
        """with_cls: also the CLS token after the final norm, (B, D) float32 (the CLS read-out's target; DINOv3 backbones)."""
        x = F.interpolate(scenes_u8.float() / 255.0, size=(self.side, self.side), mode="area")
        if self.mean.device != x.device:                   # moved once: a copy from the CPU waits for the device
            self.mean, self.std = self.mean.to(x.device), self.std.to(x.device)
        x = (x - self.mean) / self.std
        out, cls = [], []
        for i in range(0, x.shape[0], 16):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = self.net(x[i:i + 16])
            out.append(o["patch"].float())
            if with_cls:
                cls.append(o["cls"].float())
        f = torch.cat(out)
        assert f.shape[1] == (self.px // 16) ** 2, f.shape
        return (f, torch.cat(cls)) if with_cls else f

    @torch.no_grad()
    def box_cls(self, scenes_u8: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
        """The CLS token of a box of each scene: the teacher on the box's crop at its own resolution. scenes (B, 3, S, S) uint8;
        boxes (B, 4) long x0, y0, x1, y1 in scene px, squares of one side for the whole batch, a multiple of 16 px, inside the
        scene -> (B, D) float32 (the target of the CLS read-out's boxes, canvas.ClsReadout)."""
        side = int(boxes[0, 2] - boxes[0, 0])
        assert side % 16 == 0 and side > 0 and bool(((boxes[:, 2] - boxes[:, 0] == side) & (boxes[:, 3] - boxes[:, 1] == side)).all()), \
            "box_cls: squares of one side, a multiple of 16 px"
        x = torch.stack([scenes_u8[b, :, int(boxes[b, 1]):int(boxes[b, 1]) + side, int(boxes[b, 0]):int(boxes[b, 0]) + side]
                         for b in range(scenes_u8.shape[0])]).float() / 255.0
        assert x.shape[-2:] == (side, side), "box_cls: a box reaches outside the scene"
        x = (x - self.mean.to(x.device)) / self.std.to(x.device)
        cls = []
        for i in range(0, x.shape[0], 32):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                cls.append(self.net(x[i:i + 32])["cls"].float())
        return torch.cat(cls)


class Standardiser:
    """Per position and channel: (t - mean) / std, and back. stats.pt holds {"mean": (G*G, 768), "std": (G*G, 768)} (D wide
    for another backbone, and then "backbone"). backbone: the run's backbone name; statistics of another are refused."""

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
    """(B, G*G, 768) standardised teacher features -> (B, N, 768): for each token, the mean of the teacher patches its box
    covers (the patch it lies in, for a token smaller than a patch); 0 for tokens outside the scene. These are the oracle
    tokens of the first model and the targets of its encoder's head."""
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
