"""DINOv2 ViT-B/14 with four registers (Meta's DINOv2, the hub's dinov2_vitb14_reg) in plain PyTorch: one of the benchmark's teachers
(bench/teachers.py, loaded by bench/job/teacher.py). The same model as the avit package's backbone dinov2_vitb14_reg
(avit/vit.py), so that the benchmark's job code carries it.

It follows facebookresearch/dinov2 (dinov2/models/vision_transformer.py, dinov2/layers and hub/backbones.py's dinov2_vitb14_reg; Apache
2.0) module by module. A ViT-B/14: 12 layers of width 768, 12 heads of 64, GELU MLPs of 3072, LayerNorms with eps 1e-6, LayerScale on
both branches of every layer, and a final LayerNorm. The tokens: the CLS, four registers, then the patches. Positions come only from a
learned absolute table of 1 + 37 x 37 rows (the CLS's, then a 37 x 37 grid, for 518 px), added to the CLS and the patch embeddings
before the registers are put in, so the registers take no position; there is no RoPE. For another grid the 37 x 37 part is resized
bicubically with antialiasing, in float32 (the registers models' interpolate_antialias=True and interpolate_offset=0, so the output
size is given, not a scale factor). Pixels are normalised with ImageNet's mean and std. The features are the final norm's output:
"patch" (x_norm_patchtokens) and "cls" (x_norm_clstoken).

The weights are Meta's release on Hugging Face in transformers' layout (facebook/dinov2-with-registers-base, model.safetensors), which
holds the same tensors as dinov2_vitb14_reg4_pretrain.pth of facebookresearch/dinov2 (checked tensor by tensor, every one equal);
load renames them to the official names and loads them strictly.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

VITB14R = {"width": 768, "layers": 12, "heads": 12, "patch": 14, "mlp": 3072, "grid": 37, "eps": 1e-6, "registers": 4}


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


class PatchEmbed(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.proj = nn.Conv2d(3, c["width"], c["patch"], c["patch"])


class DINOv2(nn.Module):
    def __init__(s, c=VITB14R):
        super().__init__()
        s.c = c
        D, G = c["width"], c["grid"]
        s.patch_embed = PatchEmbed(c)
        s.cls_token = nn.Parameter(torch.zeros(1, 1, D))
        s.register_tokens = nn.Parameter(torch.zeros(1, c["registers"], D))
        s.pos_embed = nn.Parameter(torch.zeros(1, 1 + G * G, D))
        s.mask_token = nn.Parameter(torch.zeros(1, D))          # in the checkpoint; used by DINOv2's training only
        s.blocks = nn.ModuleList([Block(c) for _ in range(c["layers"])])
        s.norm = nn.LayerNorm(D, eps=c["eps"])

    def pos_grid(s, h, w):
        """(1 + h * w, D) float32: the CLS's row, then the table for a h x w grid (DINOv2's interpolate_pos_encoding)."""
        G = s.c["grid"]
        if (h, w) == (G, G):
            return s.pos_embed[0].float()
        t = s.pos_embed[0, 1:].float().view(G, G, -1).permute(2, 0, 1)[None]
        t = F.interpolate(t, size=(h, w), mode="bicubic", antialias=True)
        return torch.cat([s.pos_embed[0, :1].float(), t[0].permute(1, 2, 0).reshape(h * w, -1)])

    def forward(s, x):
        B, P = x.shape[0], s.c["patch"]
        h, w = x.shape[-2] // P, x.shape[-1] // P
        p = s.patch_embed.proj(x.to(s.patch_embed.proj.weight.dtype)).flatten(2).transpose(1, 2)
        t = torch.cat([s.cls_token.expand(B, -1, -1), p], 1)               # float32 (the CLS is), as in DINOv2
        t = t + s.pos_grid(h, w)[None].to(t.dtype)
        t = torch.cat([t[:, :1], s.register_tokens.expand(B, -1, -1).to(t.dtype), t[:, 1:]], 1)
        for L in s.blocks:
            t = L(t)
        t = s.norm(t)
        return {"cls": t[:, 0], "patch": t[:, 1 + s.c["registers"]:]}


def official_names(hf: dict) -> dict:
    """transformers' Dinov2WithRegistersModel tensors -> facebookresearch/dinov2's names (q, k and v joined as qkv)."""
    out = {"cls_token": hf["embeddings.cls_token"], "register_tokens": hf["embeddings.register_tokens"],
           "pos_embed": hf["embeddings.position_embeddings"], "mask_token": hf["embeddings.mask_token"],
           "patch_embed.proj.weight": hf["embeddings.patch_embeddings.projection.weight"],
           "patch_embed.proj.bias": hf["embeddings.patch_embeddings.projection.bias"],
           "norm.weight": hf["layernorm.weight"], "norm.bias": hf["layernorm.bias"]}
    for i in range(VITB14R["layers"]):
        a, b = f"blocks.{i}.", f"encoder.layer.{i}."
        q = b + "attention.attention."
        out.update({a + "norm1.weight": hf[b + "norm1.weight"], a + "norm1.bias": hf[b + "norm1.bias"],
                    a + "attn.qkv.weight": torch.cat([hf[q + n + ".weight"] for n in ("query", "key", "value")]),
                    a + "attn.qkv.bias": torch.cat([hf[q + n + ".bias"] for n in ("query", "key", "value")]),
                    a + "attn.proj.weight": hf[b + "attention.output.dense.weight"], a + "attn.proj.bias": hf[b + "attention.output.dense.bias"],
                    a + "ls1.gamma": hf[b + "layer_scale1.lambda1"], a + "norm2.weight": hf[b + "norm2.weight"],
                    a + "norm2.bias": hf[b + "norm2.bias"], a + "mlp.fc1.weight": hf[b + "mlp.fc1.weight"],
                    a + "mlp.fc1.bias": hf[b + "mlp.fc1.bias"], a + "mlp.fc2.weight": hf[b + "mlp.fc2.weight"],
                    a + "mlp.fc2.bias": hf[b + "mlp.fc2.bias"], a + "ls2.gamma": hf[b + "layer_scale2.lambda1"]})
    return out


def load(path):
    """DINOv2-B/14 with registers from facebook/dinov2-with-registers-base's model.safetensors, frozen and in eval mode. Every tensor
    of the file is used (a tensor left over stops the load)."""
    from safetensors.torch import load_file

    hf = load_file(str(path))
    sd = official_names(hf)
    used = 6 + 2 + VITB14R["layers"] * 18           # the embeddings' 6, the final norm's 2, and 18 per layer (q, k, v apart)
    assert len(hf) == used, f"{path}: {len(hf)} tensors, DINOv2-B/14 with registers has {used}"
    m = DINOv2()
    m.load_state_dict(sd, strict=True)
    for p in m.parameters():
        p.requires_grad_(False)
    return m.eval()
