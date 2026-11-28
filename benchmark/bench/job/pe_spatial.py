"""PE-Spatial-B16-512 (Meta's Perception Encoder, spatial, ViT-B/16 at 512 px) in plain PyTorch: one of the benchmark's teachers
(bench/teachers.py, loaded by bench/job/teacher.py). A copy of an earlier pe.py of this repository's package, so that the
benchmark's job code carries it (timm is not in the cluster's environment, and its PE rescales RoPE positions on grids other than
32 x 32, which PE's own code does not).

It follows facebookresearch/perception_models (core/vision_encoder/pe.py and rope.py, commit 3e352cc; Apache 2.0) module by module and
loads its released checkpoint (facebook/PE-Spatial-B16-512, PE-Spatial-B16-512.pt) strictly. A ViT-B/16: 12 layers of width 768, 12
heads, GELU MLPs of 3072, LayerNorms with eps 1e-5, no LayerScale. A CLS token, then the patches. Positions come twice: an absolute
table of 1 + 32 x 32 rows added before ln_pre (its 32 x 32 part resized bilinearly, align_corners False, for another grid, as PE does),
and 2D RoPE in every layer on all 64 dimensions of each head, a patch in column i and row j at (x, y) = (i + 1, j + 1) in patch units
(the CLS at (0, 0), so not rotated), x on the first 32 dimensions and y on the last 32, each in 16 adjacent pairs at frequencies
10000 ** (-k / 16). No final norm: its output is the last layer's residual stream. Pixels normalised with mean 0.5 and std 0.5.
Checked with the avit package: bit-identical to timm's independent implementation at 512 px.
"""
from __future__ import annotations

from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

PEB16 = {"width": 768, "layers": 12, "heads": 12, "patch": 16, "mlp": 3072, "grid": 32, "eps": 1e-5, "theta": 10000.0}
PIX_MEAN, PIX_STD = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)


def rope(xy, head_dim=64, theta=10000.0):
    """cos, sin (N, head_dim) for positions xy (N, 2) = (x, y) in patch units: x on the first half of each head, y on the second,
    each frequency on an adjacent pair of dimensions (PE's Rope2D)."""
    n = head_dim // 4
    inv = 1.0 / theta ** (torch.arange(0, 2 * n, 2, dtype=torch.float32, device=xy.device) / (2 * n))      # (n,)
    ang = torch.cat([(xy[:, a, None].float() * inv).repeat_interleave(2, -1) for a in (0, 1)], -1)
    return torch.cos(ang), torch.sin(ang)


def rot_pairs(x):
    """(..., 2m) -> each adjacent pair (a, b) to (-b, a)."""
    a, b = x.unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((-b, a), -1).flatten(-2)


def turn(x, cos, sin):
    """RoPE on the last cos.shape[0] rows of x (B, H, T, d) (the rows before them, the CLS, unrotated), in float32 and back to
    x's dtype, as PE's apply_rotary_emb."""
    R = x.shape[2] - cos.shape[0]
    y = x[:, :, R:].float()
    return torch.cat([x[:, :, :R], (y * cos + rot_pairs(y) * sin).to(x.dtype)], 2)


def grid_xy(h, w, device):
    """(h * w, 2) row-major (x, y) of a h x w patch grid: column + 1, row + 1."""
    ys, xs = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    return torch.stack([xs, ys], -1).flatten(0, 1).float() + 1.0


class Attention(nn.Module):
    def __init__(s, c):
        super().__init__()
        D = c["width"]
        s.h = c["heads"]
        s.in_proj_weight = nn.Parameter(torch.empty(3 * D, D))
        s.in_proj_bias = nn.Parameter(torch.empty(3 * D))
        s.out_proj = nn.Linear(D, D)

    def forward(s, x, cos, sin, mask=None):
        B, T, D = x.shape
        q, k, v = F.linear(x, s.in_proj_weight, s.in_proj_bias).view(B, T, 3, s.h, D // s.h).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(turn(q, cos, sin), turn(k, cos, sin), v, attn_mask=mask)
        return s.out_proj(o.transpose(1, 2).reshape(B, T, D))


class Block(nn.Module):
    def __init__(s, c):
        super().__init__()
        D = c["width"]
        s.ln_1, s.ln_2 = nn.LayerNorm(D, eps=c["eps"]), nn.LayerNorm(D, eps=c["eps"])
        s.attn = Attention(c)
        s.mlp = nn.Sequential(OrderedDict([("c_fc", nn.Linear(D, c["mlp"])), ("gelu", nn.GELU()), ("c_proj", nn.Linear(c["mlp"], D))]))

    def forward(s, x, cos, sin, mask=None):
        x = x + s.attn(s.ln_1(x), cos, sin, mask)
        return x + s.mlp(s.ln_2(x))


class Transformer(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.resblocks = nn.ModuleList([Block(c) for _ in range(c["layers"])])


class PE(nn.Module):
    def __init__(s, c=PEB16):
        super().__init__()
        s.c = c
        D, P, G = c["width"], c["patch"], c["grid"]
        s.conv1 = nn.Conv2d(3, D, P, P, bias=False)
        s.class_embedding = nn.Parameter(torch.zeros(D))
        s.positional_embedding = nn.Parameter(torch.zeros(1 + G * G, D))
        s.ln_pre = nn.LayerNorm(D, eps=c["eps"])
        s.transformer = Transformer(c)

    @property
    def blocks(s):
        return s.transformer.resblocks

    def table(s):
        """The absolute table's grid part as (1, D, G, G)."""
        G = s.c["grid"]
        return s.positional_embedding[1:].view(G, G, -1).permute(2, 0, 1)[None]

    def pos_grid(s, h, w):
        """(1 + h * w, D): the CLS's row, then the table for a h x w grid (PE's _sample_abs_posemb)."""
        G = s.c["grid"]
        if (h, w) == (G, G):
            return s.positional_embedding
        t = F.interpolate(s.table(), size=(h, w), mode="bilinear", align_corners=False)
        return torch.cat([s.positional_embedding[:1], t[0].permute(1, 2, 0).reshape(h * w, -1)])

    def pos_at(s, u):
        """(N, D): the table read bilinearly at u (N, 2) = (x, y) in [-1, 1] over the image (align_corners False, edges held), so
        that the centre of patch (i, j) of a h x w grid, u = ((2i + 1) / w - 1, (2j + 1) / h - 1), reads what pos_grid(h, w)
        gives it."""
        g = F.grid_sample(s.table(), u.to(s.positional_embedding.dtype)[None, None], mode="bilinear", padding_mode="border",
                          align_corners=False)
        return g[0, :, 0].t()

    def forward(s, x):
        B, P = x.shape[0], s.c["patch"]
        h, w = x.shape[-2] // P, x.shape[-1] // P
        p = s.conv1(x.to(s.conv1.weight.dtype)).flatten(2).transpose(1, 2)
        t = torch.cat([s.class_embedding.view(1, 1, -1).expand(B, -1, -1), p], 1) + s.pos_grid(h, w)[None]
        cos, sin = rope(grid_xy(h, w, x.device), s.c["width"] // s.c["heads"], s.c["theta"])
        t = s.ln_pre(t)
        for L in s.blocks:
            t = L(t, cos, sin)
        return {"cls": t[:, 0], "patch": t[:, 1:]}


def load(path):
    """PE-Spatial-B16-512 from its released checkpoint (PE-Spatial-B16-512.pt), frozen and in eval mode."""
    sd = torch.load(path, map_location="cpu", weights_only=True)
    sd = sd.get("state_dict", sd.get("weights", sd))
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    m = PE()
    m.load_state_dict(sd, strict=True)
    for p in m.parameters():
        p.requires_grad_(False)
    return m.eval()
