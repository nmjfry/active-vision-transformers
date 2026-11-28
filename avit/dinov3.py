"""DINOv3 in plain PyTorch, without the transformers package. The same code builds ViT-S/16, ViT-B/16, ViT-L/16 and ViT-H+/16
from their configurations (avit/backbones.py).

The model follows DINOv3ViTModel from Hugging Face transformers (4.57) module by module. It loads the config.json and
model.safetensors of that model strictly, so both give the same features. It is used twice: frozen, as the teacher on the
whole scene, and as the starting point of the foveated encoder (encoder.py).

The DINOv3 weights are under Meta's DINOv3 License. Accept it on Hugging Face and download the repository of the model, for
example facebook/dinov3-vitb16-pretrain-lvd1689m.

    net = load(folder)                  # a folder with config.json and model.safetensors
    out = net(pixels)                   # pixels (B, 3, H, W), ImageNet-normalised, H and W multiples of 16
    out["patch"]                        # (B, H/16 * W/16, D) after the final LayerNorm; D is 768 for ViT-B/16
    out["cls"]                          # (B, D) after the final LayerNorm
"""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# The fields this code reads from the config.json of facebook/dinov3-vitb16-pretrain-lvd1689m. With them a trained encoder
# can be built without the weights folder.
VITB16 = {"hidden_size": 768, "intermediate_size": 3072, "num_attention_heads": 12, "num_hidden_layers": 12,
          "num_register_tokens": 4, "patch_size": 16, "num_channels": 3, "rope_theta": 100.0, "layer_norm_eps": 1e-5,
          "hidden_act": "gelu", "use_gated_mlp": False, "mlp_bias": True, "query_bias": True, "key_bias": False,
          "value_bias": True, "proj_bias": True}


def read_safetensors(path):
    """Read a safetensors file directly: an 8-byte header length, a JSON header, then raw little-endian tensors."""
    dt = {"F32": np.float32, "F16": np.float16, "I64": np.int64, "BOOL": np.bool_}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        data = f.read()
    out = {}
    for k, v in header.items():
        if k == "__metadata__":
            continue
        a, b = v["data_offsets"]
        if v["dtype"] == "BF16":
            t = torch.from_numpy(np.frombuffer(data[a:b], dtype=np.uint16).copy()).view(torch.bfloat16).float()
        else:
            t = torch.from_numpy(np.frombuffer(data[a:b], dtype=dt[v["dtype"]]).copy())
        out[k] = t.reshape(v["shape"])
    return out


class Embeddings(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.cls_token = nn.Parameter(torch.zeros(1, 1, c["hidden_size"]))
        s.mask_token = nn.Parameter(torch.zeros(1, 1, c["hidden_size"]))
        s.register_tokens = nn.Parameter(torch.zeros(1, c.get("num_register_tokens", 0), c["hidden_size"]))
        s.patch_embeddings = nn.Conv2d(c.get("num_channels", 3), c["hidden_size"], c["patch_size"], c["patch_size"])

    def forward(s, x):
        p = s.patch_embeddings(x.to(s.patch_embeddings.weight.dtype)).flatten(2).transpose(1, 2)
        B = x.shape[0]
        return torch.cat([s.cls_token.expand(B, -1, -1), s.register_tokens.expand(B, -1, -1), p], 1)


def rope(c, h, w, device):
    """Return the RoPE rotation for an h x w grid: cos and sin, each (h * w, head_dim). The patch centres have coordinates in
    [-1, 1], as in DINOv3ViTRopePositionEmbedding at inference, where there is no augmentation.
    c["rope_normalize"] is normalize_coords in DINOv3. "separate", the default, divides each axis by its own patch count, as
    in the released DINOv3 models. "max" divides both by the longer one, as in the VGGT-Omega encoder (vggt_omega.py). A
    square image gets the same coordinates either way.
    c["rope_periods"], if given, are used in place of the periods from rope_theta. The VGGT-Omega checkpoint stores its own,
    which are the DINOv3 periods rounded to bfloat16."""
    hd = c["hidden_size"] // c["num_attention_heads"]
    inv = 1 / c.get("rope_theta", 100.0) ** torch.arange(0, 1, 4 / hd, dtype=torch.float32, device=device)
    if c.get("rope_periods") is not None:
        inv = 1 / torch.tensor(c["rope_periods"], dtype=torch.float32, device=device)
    norm = c.get("rope_normalize", "separate")
    assert norm in ("separate", "max"), norm
    dh, dw = (h, w) if norm == "separate" else (max(h, w),) * 2
    ch = torch.arange(0.5, h, dtype=torch.float32, device=device) / dh
    cw = torch.arange(0.5, w, dtype=torch.float32, device=device) / dw
    co = 2.0 * torch.stack(torch.meshgrid(ch, cw, indexing="ij"), -1).flatten(0, 1) - 1.0
    ang = (2 * math.pi * co[:, :, None] * inv[None, None, :]).flatten(1, 2).tile(2)
    return torch.cos(ang), torch.sin(ang)


def rot_half(x):
    a, b = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-b, a), -1)


class Attention(nn.Module):
    def __init__(s, c):
        super().__init__()
        D = c["hidden_size"]; s.h = c["num_attention_heads"]
        s.q_proj = nn.Linear(D, D, bias=c.get("query_bias", True))
        s.k_proj = nn.Linear(D, D, bias=c.get("key_bias", False))
        s.v_proj = nn.Linear(D, D, bias=c.get("value_bias", True))
        s.o_proj = nn.Linear(D, D, bias=c.get("proj_bias", True))

    def forward(s, x, cos, sin):
        B, N, D = x.shape
        q, k, v = (f(x).view(B, N, s.h, D // s.h).transpose(1, 2) for f in (s.q_proj, s.k_proj, s.v_proj))
        P = cos.shape[0]; R = N - P                                       # prefix tokens (CLS, registers) get no rotation
        cos, sin = cos.to(q.dtype), sin.to(q.dtype)
        q = torch.cat([q[:, :, :R], q[:, :, R:] * cos + rot_half(q[:, :, R:]) * sin], 2)
        k = torch.cat([k[:, :, :R], k[:, :, R:] * cos + rot_half(k[:, :, R:]) * sin], 2)
        o = F.scaled_dot_product_attention(q, k, v)
        return s.o_proj(o.transpose(1, 2).reshape(B, N, D))


class LayerScale(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.lambda1 = nn.Parameter(torch.ones(c["hidden_size"]))

    def forward(s, x):
        return x * s.lambda1


class MLP(nn.Module):
    def __init__(s, c):
        super().__init__()
        D, I, b = c["hidden_size"], c["intermediate_size"], c.get("mlp_bias", True)
        s.gated = c.get("use_gated_mlp", False)
        if s.gated:
            s.gate_proj = nn.Linear(D, I, bias=b)
        s.up_proj = nn.Linear(D, I, bias=b); s.down_proj = nn.Linear(I, D, bias=b)
        assert c.get("hidden_act", "gelu") in ("gelu", "silu"), c.get("hidden_act")
        s.act = F.gelu if c.get("hidden_act", "gelu") == "gelu" else F.silu

    def forward(s, x):
        return s.down_proj(s.act(s.gate_proj(x)) * s.up_proj(x)) if s.gated else s.down_proj(s.act(s.up_proj(x)))


class Layer(nn.Module):
    def __init__(s, c):
        super().__init__()
        eps = c.get("layer_norm_eps", 1e-5)
        s.norm1 = nn.LayerNorm(c["hidden_size"], eps=eps); s.attention = Attention(c); s.layer_scale1 = LayerScale(c)
        s.norm2 = nn.LayerNorm(c["hidden_size"], eps=eps); s.mlp = MLP(c); s.layer_scale2 = LayerScale(c)

    def forward(s, x, cos, sin):
        x = x + s.layer_scale1(s.attention(s.norm1(x), cos, sin))
        return x + s.layer_scale2(s.mlp(s.norm2(x)))


class DINOv3(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.c = c
        s.embeddings = Embeddings(c)
        s.layer = nn.ModuleList([Layer(c) for _ in range(c["num_hidden_layers"])])
        s.norm = nn.LayerNorm(c["hidden_size"], eps=c.get("layer_norm_eps", 1e-5))

    def forward(s, x):
        ps = s.c["patch_size"]
        h, w = x.shape[-2] // ps, x.shape[-1] // ps
        cos, sin = rope(s.c, h, w, x.device)
        t = s.embeddings(x)
        for L in s.layer:
            t = L(t, cos, sin)
        t = s.norm(t)
        R = 1 + s.c.get("num_register_tokens", 0)
        return {"cls": t[:, 0], "patch": t[:, R:]}


def load(folder, check=None):
    """Load DINOv3 from a folder with config.json and model.safetensors, frozen and in eval mode. check: an optional function
    that gets the config from the folder and refuses a model other than the one asked for (backbones.check_dinov3_config)."""
    folder = Path(folder)
    c = json.load(open(folder / "config.json"))
    if check is not None:
        check(c)
    m = DINOv3(c)
    sd = read_safetensors(folder / "model.safetensors")
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not missing and not unexpected, (missing[:5], unexpected[:5])
    for p in m.parameters():
        p.requires_grad_(False)
    return m.eval()
