"""C-RADIOv3-B (NVIDIA's AM-RADIO family, the commercial-licence v3 release in the base size) in plain PyTorch: one of the benchmark's
teachers (bench/teachers.py, loaded by bench/job/teacher.py). The same model as the avit package's backbone cradio_v3_b
(avit/vit.py), so that the benchmark's job code carries it.

It follows the nvidia/C-RADIOv3-B repository's code (radio_model.py, vit_patch_generator.py, enable_cpe_support.py, and timm's
VisionTransformer blocks): 12 layers of width 768, 12 heads of 64, GELU MLPs of 3072, LayerNorms with eps 1e-6, layer scales on both
branches of every layer, and no final norm (C-RADIO replaces it by an identity). The patch generator embeds each 16 x 16 patch linearly
without a bias, on the patch flattened as channel, row, column (so the weight is a convolution's), and adds a learned table of 128 x 128
rows (for images up to 2048 px); for another grid the table is resized bilinearly with align_corners=True to the grid's larger side, then
the grid's window is cut from it (its inference path; the random crops are training only). Its 8 prefix tokens (4 summary tokens, one per
teacher it was distilled from, and 4 registers) come before the patches and take no position. There is no RoPE. Pixels are normalised with
OpenAI CLIP's mean and std (its input conditioner, checked against the file). The features are the last block's patch tokens, the model's
spatial features: "patch". It has no single CLS (the summary tokens are its teachers' summaries), so the teacher declares none.

The weights are NVIDIA's release on Hugging Face (nvidia/C-RADIOv3-B, model.safetensors); load reads the backbone's tensors under the
official names and loads them strictly; the summary indices and timm's unused register token are the only tensors left out.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

VITB16 = {"width": 768, "layers": 12, "heads": 12, "patch": 16, "mlp": 3072, "grid": 128, "eps": 1e-6, "prefix": 8}
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
M = "radio_model.model."


class LayerScale(nn.Module):
    def __init__(s, D):
        super().__init__()
        s.gamma = nn.Parameter(torch.ones(D))

    def forward(s, x):
        return x * s.gamma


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
        s.ls1, s.ls2 = LayerScale(D), LayerScale(D)
        s.mlp = Mlp(D, c["mlp"])

    def forward(s, x):
        x = x + s.ls1(s.attn(s.norm1(x)))
        return x + s.ls2(s.mlp(s.norm2(x)))


class CRADIO(nn.Module):
    def __init__(s, c=VITB16):
        super().__init__()
        s.c = c
        D, G = c["width"], c["grid"]
        s.embedder = nn.Conv2d(3, D, c["patch"], c["patch"], bias=False)     # the patch generator's Linear, as a convolution
        s.pos_embed = nn.Parameter(torch.zeros(1, G * G, D))
        s.prefix = nn.Parameter(torch.zeros(c["prefix"], D))                  # cls_token.token: 4 summary tokens, 4 registers
        s.blocks = nn.ModuleList([Block(c) for _ in range(c["layers"])])

    def pos_grid(s, h, w):
        """(h * w, D): the table for a h x w grid (the patch generator's _get_pos_embeddings at inference), resized in float32."""
        G = s.c["grid"]
        if (h, w) == (G, G):
            return s.pos_embed[0]
        t = s.pos_embed[0].view(G, G, -1).permute(2, 0, 1)[None]
        m = max(h, w)
        t = F.interpolate(t.float(), size=(m, m), mode="bilinear", align_corners=True)[..., :h, :w].to(t.dtype)
        return t[0].permute(1, 2, 0).reshape(h * w, -1)

    def forward(s, x):
        B, P = x.shape[0], s.c["patch"]
        h, w = x.shape[-2] // P, x.shape[-1] // P
        p = s.embedder(x.to(s.embedder.weight.dtype)).flatten(2).transpose(1, 2)
        p = p + s.pos_grid(h, w)[None].to(p.dtype)
        t = torch.cat([s.prefix[None].expand(B, -1, -1).to(p.dtype), p], 1)
        for L in s.blocks:
            t = L(t)
        R = s.c["prefix"]
        return {"patch": t[:, R:], "summary": t[:, :R]}


def official_names(sd: dict, c=VITB16) -> dict:
    """The release's tensors -> this module's names. The layer scales are ls1.grandma and ls2.grandma in the released file (C-RADIO's own
    LayerScale renames timm's gamma); either name is read."""
    D, P = c["width"], c["patch"]
    g = M + "patch_generator."
    out = {"embedder.weight": sd[g + "embedder.weight"].view(D, 3, P, P), "pos_embed": sd[g + "pos_embed"],
           "prefix": sd[g + "cls_token.token"]}
    for i in range(c["layers"]):
        r = f"{M}blocks.{i}."
        ls = lambda n: sd[r + f"{n}.grandma"] if r + f"{n}.grandma" in sd else sd[r + f"{n}.gamma"]
        a = f"blocks.{i}."
        out.update({a + "norm1.weight": sd[r + "norm1.weight"], a + "norm1.bias": sd[r + "norm1.bias"],
                    a + "attn.qkv.weight": sd[r + "attn.qkv.weight"], a + "attn.qkv.bias": sd[r + "attn.qkv.bias"],
                    a + "attn.proj.weight": sd[r + "attn.proj.weight"], a + "attn.proj.bias": sd[r + "attn.proj.bias"],
                    a + "ls1.gamma": ls("ls1"), a + "norm2.weight": sd[r + "norm2.weight"], a + "norm2.bias": sd[r + "norm2.bias"],
                    a + "mlp.fc1.weight": sd[r + "mlp.fc1.weight"], a + "mlp.fc1.bias": sd[r + "mlp.fc1.bias"],
                    a + "mlp.fc2.weight": sd[r + "mlp.fc2.weight"], a + "mlp.fc2.bias": sd[r + "mlp.fc2.bias"], a + "ls2.gamma": ls("ls2")})
    return out


def load(path):
    """C-RADIOv3-B from nvidia/C-RADIOv3-B's model.safetensors, frozen and in eval mode. Every tensor of the file is used or named as
    unused (the summary indices, timm's register token); the input conditioner must be CLIP's normalisation."""
    from safetensors.torch import load_file

    sd = load_file(str(path))
    for name, want in (("norm_mean", CLIP_MEAN), ("norm_std", CLIP_STD)):
        have = sd["radio_model.input_conditioner." + name].flatten().float()
        assert torch.allclose(have, torch.tensor(want)), (name, have, want)
    used = 3 + 2 + 14 * VITB16["layers"]           # the patch generator's 3, the conditioner's 2, and 14 per layer
    unused = {"radio_model.summary_idxs", M + "reg_token"}
    assert len(sd) == used + len(unused) and unused <= set(sd), f"{path}: {len(sd)} tensors, C-RADIOv3-B's release has {used + len(unused)}"
    m = CRADIO()
    m.load_state_dict(official_names(sd), strict=True)
    for p in m.parameters():
        p.requires_grad_(False)
    return m.eval()
