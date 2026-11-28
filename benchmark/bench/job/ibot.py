"""iBOT ViT-B/16 (ByteDance's iBOT, the ImageNet-1K model with block masks: its teacher weights) in plain PyTorch: one of the benchmark's
teachers (bench/teachers.py, loaded by bench/job/teacher.py). The same model as the avit package's backbone ibot_vitb16
(avit/vit.py), so that the benchmark's job code carries it.

It follows bytedance/ibot (models/vision_transformer.py, vit_base; Apache 2.0), which is DINO's ViT: 12 layers of width 768, 12 heads of
64, GELU MLPs of 3072, LayerNorms with eps 1e-6, no layer scales, and a final LayerNorm. The tokens: the CLS, then the patches. Positions
come only from a learned absolute table of 1 + 14 x 14 rows (the CLS's, then a 14 x 14 grid, for 224 px), added to the CLS and the patch
embeddings; there is no RoPE. For another grid the 14 x 14 part is resized bicubically (align_corners=False) by the scale factor
(side + 0.1) / 14, not to a size (interpolate_pos_encoding, DINO's offset against rounding), so the source coordinates follow that factor.
Pixels are normalised with ImageNet's mean and std. The features are the final norm's output: "patch" and "cls".

The weights are not on Hugging Face: bytedance/ibot's release vitb_16/checkpoint_teacher.pth ({"state_dict": ...}), which the benchmark
keeps in the teacher's folder of the heads store (bench/job/teacher.py, FILES). load renames nothing: the file holds the official names;
"module." and "backbone." are stripped as ibot's load_pretrained_weights does, and the projection head (head.*, training only) is the only
part left out.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

VITB16 = {"width": 768, "layers": 12, "heads": 12, "patch": 16, "mlp": 3072, "grid": 14, "eps": 1e-6}


class Mlp(nn.Module):
    def __init__(s, D, H):
        super().__init__()
        s.fc1, s.act, s.fc2 = nn.Linear(D, H), nn.GELU(), nn.Linear(H, D)

    def forward(s, x):
        return s.fc2(s.act(s.fc1(x)))


class Attention(nn.Module):
    def __init__(s, c):
        super().__init__()
        D = c["width"]
        s.h = c["heads"]
        s.qkv = nn.Linear(D, 3 * D)
        s.proj = nn.Linear(D, D)

    def forward(s, x):
        B, T, D = x.shape
        q, k, v = s.qkv(x).view(B, T, 3, s.h, D // s.h).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, k, v)
        return s.proj(o.transpose(1, 2).reshape(B, T, D))


class Block(nn.Module):
    def __init__(s, c):
        super().__init__()
        D = c["width"]
        s.norm1, s.norm2 = nn.LayerNorm(D, eps=c["eps"]), nn.LayerNorm(D, eps=c["eps"])
        s.attn = Attention(c)
        s.mlp = Mlp(D, c["mlp"])

    def forward(s, x):
        x = x + s.attn(s.norm1(x))
        return x + s.mlp(s.norm2(x))


class PatchEmbed(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.proj = nn.Conv2d(3, c["width"], c["patch"], c["patch"])


class IBOT(nn.Module):
    def __init__(s, c=VITB16):
        super().__init__()
        s.c = c
        D, G = c["width"], c["grid"]
        s.patch_embed = PatchEmbed(c)
        s.cls_token = nn.Parameter(torch.zeros(1, 1, D))
        s.pos_embed = nn.Parameter(torch.zeros(1, 1 + G * G, D))
        s.blocks = nn.ModuleList([Block(c) for _ in range(c["layers"])])
        s.norm = nn.LayerNorm(D, eps=c["eps"])

    def pos_grid(s, h, w):
        """(1 + h * w, D): the CLS's row, then the table for a h x w grid (iBOT's interpolate_pos_encoding)."""
        G = s.c["grid"]
        if (h, w) == (G, G):
            return s.pos_embed[0]
        t = s.pos_embed[0, 1:].view(G, G, -1).permute(2, 0, 1)[None]
        t = F.interpolate(t, scale_factor=((h + 0.1) / G, (w + 0.1) / G), mode="bicubic")
        assert t.shape[-2:] == (h, w), (t.shape, h, w)
        return torch.cat([s.pos_embed[0, :1], t[0].permute(1, 2, 0).reshape(h * w, -1)])

    def forward(s, x):
        B, P = x.shape[0], s.c["patch"]
        h, w = x.shape[-2] // P, x.shape[-1] // P
        p = s.patch_embed.proj(x.to(s.patch_embed.proj.weight.dtype)).flatten(2).transpose(1, 2)
        t = torch.cat([s.cls_token.expand(B, -1, -1), p], 1)
        t = t + s.pos_grid(h, w)[None].to(t.dtype)
        for L in s.blocks:
            t = L(t)
        t = s.norm(t)
        return {"cls": t[:, 0], "patch": t[:, 1:]}


def load(path):
    """iBOT ViT-B/16 from bytedance/ibot's checkpoint_teacher.pth, frozen and in eval mode. Every tensor but the projection head is used
    (any other left over stops the load)."""
    ck = torch.load(str(path), map_location="cpu", weights_only=True)
    sd = ck.get("state_dict", ck)
    sd = {k.replace("module.", "").replace("backbone.", ""): v for k, v in sd.items()}
    m = IBOT()
    mine = set(m.state_dict())
    rest = sorted(k for k in sd if k not in mine and not k.startswith("head.") and k != "masked_embed")
    assert not rest, f"{path}: tensors iBOT ViT-B/16 does not have: {rest[:6]}"
    m.load_state_dict({k: v for k, v in sd.items() if k in mine}, strict=True)
    for p in m.parameters():
        p.requires_grad_(False)
    return m.eval()
