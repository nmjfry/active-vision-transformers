"""Perception Encoder (PE-Spatial), SigLIP 2, C-RADIO, DINOv2 and iBOT in plain PyTorch (no transformers, timm or einops), for
the backbones other than DINOv3 (avit/backbones.py; DINOv3 has its own module, dinov3.py).

The five are plain pre-norm ViTs (patch 16, DINOv2 patch 14) and differ only in the entry's fields: prefix tokens, a learned absolute
position table and how it is resized, PE's 2D RoPE, a LayerNorm after the embedding (PE), a final LayerNorm (SigLIP 2),
per-channel layer scales (C-RADIO, DINOv2), the activation and the LayerNorms' epsilon. ViT holds them under this module's own names;
each family's loader (load) renames the official checkpoint's tensors and loads them strictly, so a tensor that is neither
used nor named as unused stops the load. Written from the official code (perception_models core/vision_encoder/pe.py and
rope.py; transformers' modeling_siglip.py; C-RADIOv3-B's vit_patch_generator.py, radio_model.py and enable_cpe_support.py;
facebookresearch/dinov2's models/vision_transformer.py, layers and hub/backbones.py; bytedance/ibot's
models/vision_transformer.py and utils.load_pretrained_weights);
the comparison with the official implementations needs the downloaded weights (backbones/DOWNLOADS.md of the work notes).

    net = load(folder, entry)            # the weights folder (entry.weights in it), frozen, in eval mode
    out = net(pixels)                    # (B, 3, H, W) normalised with entry.mean and entry.std, H and W multiples of the patch
    out["patch"] (B, H/P * W/P, D)       # the target: after the final norm when the model has one, row-major (P: entry.patch)

PE's RoPE (rope.py there, Rope2D with a CLS token): each head's 64 dimensions are 32 pairs of neighbours (2m, 2m + 1); pairs
0 to 15 turn with the column, 16 to 31 with the row, pair m by the coordinate times theta^(-(m mod 16) / 16), theta = 10000,
coordinates in patches counted from 1 (patch i of a row is at i + 1); the CLS token is at 0, so it is not turned. The table
(32 x 32, with a first row for the CLS token) is resized to the image's grid bilinearly (align_corners=False). SigLIP 2's
table (32 x 32 at 512 px) is resized bicubically (align_corners=False), as transformers' interpolate_pos_encoding. C-RADIO's
table (128 x 128, for images up to 2048 px) is resized bilinearly with align_corners=True, as its patch generator does at
inference; its 8 prefix tokens get no position. DINOv2 (the registers models, dinov2_vitb14_reg): patch 14, a 37 x 37 table
(518 px) with a first row for the CLS token, resized to the image's grid bicubically with antialiasing in float32 (the
registers models' interpolate_antialias=True and interpolate_offset=0, so the output size is given, not a scale factor); its CLS
takes its row and its 4 registers none (they come in after the table is added), a final LayerNorm, eps 1e-6, layer scales.
iBOT (DINO's ViT): a 14 x 14 table (224 px) with a first row for the CLS token, resized for another grid bicubically
(align_corners=False) by the scale factor (side + 0.1) / 14 rather than to a size (interpolate_pos_encoding, DINO's offset
against rounding), so the source coordinates follow that factor; no layer scales, a final LayerNorm, eps 1e-6.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    """One pre-norm layer: x + ls1 * attention(norm1(x)), then x + ls2 * MLP(norm2(x)). rot: cos, sin (B or 1, 1, N,
    head_dim) for the last N tokens (PE's neighbour pairs), or None; keep: an attention mask (B, 1, 1, T), or None."""

    def __init__(s, bb):
        super().__init__()
        D = bb.width
        s.h = bb.heads
        s.norm1, s.norm2 = nn.LayerNorm(D, eps=bb.eps), nn.LayerNorm(D, eps=bb.eps)
        s.qkv, s.proj = nn.Linear(D, 3 * D), nn.Linear(D, D)
        s.fc1, s.fc2 = nn.Linear(D, bb.mlp), nn.Linear(bb.mlp, D)
        s.ls1 = nn.Parameter(torch.ones(D)) if bb.layerscale else None
        s.ls2 = nn.Parameter(torch.ones(D)) if bb.layerscale else None
        s.tanh = bb.act.startswith("gelu, tanh")

    def forward(s, x, rot=None, keep=None):
        B, T, D = x.shape
        q, k, v = s.qkv(s.norm1(x)).view(B, T, 3, s.h, D // s.h).permute(2, 0, 3, 1, 4)
        if rot is not None:
            q, k = rotate_pairs(q, *rot), rotate_pairs(k, *rot)
        o = s.proj(F.scaled_dot_product_attention(q, k, v, attn_mask=keep).transpose(1, 2).reshape(B, T, D))
        x = x + (o * s.ls1 if s.ls1 is not None else o)
        m = s.fc2(F.gelu(s.fc1(s.norm2(x)), approximate="tanh" if s.tanh else "none"))
        return x + (m * s.ls2 if s.ls2 is not None else m)


def rotate_pairs(x, cos, sin):
    """PE's rotation of the last cos.shape[-2] tokens of x (B, H, T, head_dim), dimensions paired as neighbours, in float32
    and back to x's type (as PE's apply_rotary_emb with autocast off); the tokens before them (the CLS) are not turned."""
    N = cos.shape[-2]
    R = x.shape[2] - N
    y = x[:, :, R:].float()
    y2 = torch.stack((-y[..., 1::2], y[..., 0::2]), -1).flatten(-2)
    return torch.cat([x[:, :, :R], (y * cos + y2 * sin).to(x.dtype)], 2)


def pe_pair_angles(col, row, head_dim, theta):
    """(...) coordinates in patches -> (..., head_dim / 2) PE's angle of each pair (module docstring): pairs 0 .. n-1 the
    column, n .. 2n-1 the row, n = head_dim / 4."""
    n = head_dim // 4
    f = 1.0 / theta ** (torch.arange(0, 2 * n, 2, device=col.device)[:n].float() / (2 * n))
    return torch.cat([col[..., None].float() * f, row[..., None].float() * f], -1)


def pairs_to_dims(a):
    """(..., n_pairs) angles -> (..., head_dim): each pair's angle on its two neighbouring dimensions."""
    return a.repeat_interleave(2, -1)


class ViT(nn.Module):
    """The model of an entry (module docstring), random weights until loaded."""

    def __init__(s, bb):
        super().__init__()
        D = bb.width
        s.bb = bb
        s.patch_embed = nn.Conv2d(3, D, bb.patch, bb.patch, bias=bb.patch_bias)
        s.prefix = nn.Parameter(torch.zeros(bb.prefix, D)) if bb.prefix else None
        s.table = nn.Parameter(torch.zeros(bb.table ** 2, D)) if bb.table else None
        s.prefix_pos = nn.Parameter(torch.zeros(bb.prefix, D)) if bb.table_cls else None     # PE: the CLS's row of the table
        s.ln_pre = nn.LayerNorm(D, eps=bb.eps) if bb.ln_pre else None
        s.layer = nn.ModuleList([Block(bb) for _ in range(bb.depth)])
        s.norm = nn.LayerNorm(D, eps=bb.eps) if bb.final_norm else nn.Identity()

    def table_grid(s, h, w):
        """(h * w, D): the table resized to an h x w grid by the model's own method (module docstring), in the table's own
        type (float32) as PE and SigLIP 2 resize it; C-RADIO resizes in float32 whatever the type, and so does this."""
        bb, T = s.bb, s.bb.table
        if (h, w) == (T, T):
            return s.table
        t = s.table.view(1, T, T, -1).permute(0, 3, 1, 2)
        if bb.table_resize == "bilinear":
            t = F.interpolate(t, size=(h, w), mode="bilinear", align_corners=False)
        elif bb.table_resize == "bicubic":
            t = F.interpolate(t, size=(h, w), mode="bicubic", align_corners=False)
        elif bb.table_resize == "bicubic_antialias":       # DINOv2's registers models, in float32 as DINOv2 resizes
            t = F.interpolate(t.float(), size=(h, w), mode="bicubic", antialias=True).to(t.dtype)
        elif bb.table_resize == "bicubic_offset":          # DINO and iBOT: by the scale factor, rows by h and columns by w
            t = F.interpolate(t, scale_factor=((h + 0.1) / T, (w + 0.1) / T), mode="bicubic")
            assert t.shape[-2:] == (h, w), (t.shape, h, w)
        else:
            assert bb.table_resize == "bilinear_corners", bb.table_resize
            m = max(h, w)                                  # C-RADIO: to the larger side, then the window of the grid
            t = F.interpolate(t.float(), size=(m, m), mode="bilinear", align_corners=True)[..., :h, :w].to(t.dtype)
        return t.permute(0, 2, 3, 1).reshape(h * w, -1)

    def start(s, p):
        """The prefix tokens (with their own table row, PE) before the patch tokens p (B, N, D), and the LayerNorm after the
        embedding (PE)."""
        B = p.shape[0]
        if s.prefix is not None:
            pre = s.prefix + s.prefix_pos if s.prefix_pos is not None else s.prefix
            p = torch.cat([pre[None].expand(B, -1, -1), p], 1)
        return s.ln_pre(p) if s.ln_pre is not None else p

    def rope_grid(s, h, w, device):
        """cos, sin (1, 1, h * w, head_dim): PE's rotation of an h x w grid, coordinates counted from 1."""
        r, c = torch.meshgrid(torch.arange(h, device=device) + 1, torch.arange(w, device=device) + 1, indexing="ij")
        a = pairs_to_dims(pe_pair_angles(c.flatten(), r.flatten(), s.bb.head_dim, s.bb.rope_theta))
        return torch.cos(a)[None, None], torch.sin(a)[None, None]

    def forward(s, x):
        bb = s.bb
        h, w = x.shape[-2] // bb.patch, x.shape[-1] // bb.patch
        p = s.patch_embed(x.to(s.patch_embed.weight.dtype)).flatten(2).transpose(1, 2)
        if s.table is not None:
            p = p + s.table_grid(h, w)
        t = s.start(p)
        rot = s.rope_grid(h, w, x.device) if bb.rope else None
        for L in s.layer:
            t = L(t, rot)
        t = s.norm(t)
        return {"patch": t[:, bb.prefix:], "prefix": t[:, :bb.prefix]}


# -------------------------------------------------------------------------------------------------------- the weights
def read_safetensors(path, keep=lambda k: True):
    """The tensors of a safetensors file whose names pass keep, read one by one (8-byte header length, JSON header, raw
    little-endian data), so that the text model of SigLIP 2's file is not read."""
    dt = {"F32": np.float32, "F16": np.float16, "I64": np.int64, "BOOL": np.bool_}
    out = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        for k, v in header.items():
            if k == "__metadata__" or not keep(k):
                continue
            a, b = v["data_offsets"]
            f.seek(8 + n + a)
            buf = f.read(b - a)
            if v["dtype"] == "BF16":
                t = torch.from_numpy(np.frombuffer(buf, dtype=np.uint16).copy()).view(torch.bfloat16).float()
            else:
                t = torch.from_numpy(np.frombuffer(buf, dtype=dt[v["dtype"]]).copy())
            out[k] = t.reshape(v["shape"])
    return out


def _blocks(bb, sd, used, names):
    """The layers' tensors under this module's names; names(i) maps each to the official name (a tuple of names is
    concatenated: SigLIP 2's separate q, k and v)."""
    out = {}
    for i in range(bb.depth):
        for mine, theirs in names(i).items():
            if theirs is None:
                continue
            if isinstance(theirs, tuple):
                out[f"layer.{i}.{mine}"] = torch.cat([sd[t] for t in theirs])
                used.update(theirs)
            else:
                out[f"layer.{i}.{mine}"] = sd[theirs]
                used.add(theirs)
    return out


def from_pe(sd, bb):
    """PE's VisionTransformer state dict (perception_models; also inside "state_dict", "weights" or under "visual.")."""
    sd = sd.get("state_dict", sd.get("weights", sd))
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    if any(k.startswith("visual.") for k in sd):
        sd = {k[len("visual."):]: v for k, v in sd.items() if k.startswith("visual.")}
    used = {"conv1.weight", "class_embedding", "positional_embedding", "ln_pre.weight", "ln_pre.bias"}
    pos = sd["positional_embedding"]
    out = {"patch_embed.weight": sd["conv1.weight"], "prefix": sd["class_embedding"].view(1, -1),
           "prefix_pos": pos[:1], "table": pos[1:], "ln_pre.weight": sd["ln_pre.weight"], "ln_pre.bias": sd["ln_pre.bias"]}

    def names(i):
        r = f"transformer.resblocks.{i}."
        return {"norm1.weight": r + "ln_1.weight", "norm1.bias": r + "ln_1.bias", "qkv.weight": r + "attn.in_proj_weight",
                "qkv.bias": r + "attn.in_proj_bias", "proj.weight": r + "attn.out_proj.weight",
                "proj.bias": r + "attn.out_proj.bias", "norm2.weight": r + "ln_2.weight", "norm2.bias": r + "ln_2.bias",
                "fc1.weight": r + "mlp.c_fc.weight", "fc1.bias": r + "mlp.c_fc.bias", "fc2.weight": r + "mlp.c_proj.weight",
                "fc2.bias": r + "mlp.c_proj.bias"}
    out.update(_blocks(bb, sd, used, names))
    return out, sd, used, ()


def from_siglip2(sd, bb):
    """transformers' SiglipModel state dict (vision_model.*; the text model, the pooling head and the logit scale and bias
    are not used)."""
    v = "vision_model."
    used = {v + "embeddings.patch_embedding.weight", v + "embeddings.patch_embedding.bias",
            v + "embeddings.position_embedding.weight", v + "post_layernorm.weight", v + "post_layernorm.bias"}
    out = {"patch_embed.weight": sd[v + "embeddings.patch_embedding.weight"],
           "patch_embed.bias": sd[v + "embeddings.patch_embedding.bias"],
           "table": sd[v + "embeddings.position_embedding.weight"],
           "norm.weight": sd[v + "post_layernorm.weight"], "norm.bias": sd[v + "post_layernorm.bias"]}

    def names(i):
        r = f"{v}encoder.layers.{i}."
        a = r + "self_attn."
        return {"norm1.weight": r + "layer_norm1.weight", "norm1.bias": r + "layer_norm1.bias",
                "qkv.weight": (a + "q_proj.weight", a + "k_proj.weight", a + "v_proj.weight"),
                "qkv.bias": (a + "q_proj.bias", a + "k_proj.bias", a + "v_proj.bias"),
                "proj.weight": a + "out_proj.weight", "proj.bias": a + "out_proj.bias",
                "norm2.weight": r + "layer_norm2.weight", "norm2.bias": r + "layer_norm2.bias",
                "fc1.weight": r + "mlp.fc1.weight", "fc1.bias": r + "mlp.fc1.bias", "fc2.weight": r + "mlp.fc2.weight",
                "fc2.bias": r + "mlp.fc2.bias"}
    out.update(_blocks(bb, sd, used, names))
    return out, sd, used, (v + "head.", "text_model.", "logit_scale", "logit_bias")


def from_radio(sd, bb):
    """C-RADIOv3's Hugging Face state dict (radio_model.*): the patch generator's linear embedding (on patches flattened as
    channel, row, column, so a convolution's weight), its 128 x 128 table, its 8 prefix tokens, and timm's blocks. The input
    conditioner's mean and std are checked against the entry's; timm's unused register token is not used. The layer scales
    are named ls1.grandma and ls2.grandma in the released file (C-RADIO's own LayerScale, dinov2_arch.py, renames timm's
    gamma, which Hugging Face's loader would rename); like C-RADIO's loader, either name is read."""
    m = "radio_model.model."
    g = m + "patch_generator."
    D = bb.width
    used = {g + "embedder.weight", g + "pos_embed", g + "cls_token.token"}
    out = {"patch_embed.weight": sd[g + "embedder.weight"].view(D, 3, bb.patch, bb.patch),
           "table": sd[g + "pos_embed"].reshape(-1, D), "prefix": sd[g + "cls_token.token"]}
    for k, want in (("norm_mean", bb.mean), ("norm_std", bb.std)):
        name = "radio_model.input_conditioner." + k
        if name in sd:
            assert torch.allclose(sd[name].flatten().float(), torch.tensor(want)), (name, sd[name].flatten(), want)
            used.add(name)

    def names(i):
        r = f"{m}blocks.{i}."
        ls = lambda n: r + f"{n}.grandma" if r + f"{n}.grandma" in sd else r + f"{n}.gamma"
        return {"norm1.weight": r + "norm1.weight", "norm1.bias": r + "norm1.bias", "qkv.weight": r + "attn.qkv.weight",
                "qkv.bias": r + "attn.qkv.bias", "proj.weight": r + "attn.proj.weight", "proj.bias": r + "attn.proj.bias",
                "ls1": ls("ls1"), "norm2.weight": r + "norm2.weight", "norm2.bias": r + "norm2.bias",
                "fc1.weight": r + "mlp.fc1.weight", "fc1.bias": r + "mlp.fc1.bias", "fc2.weight": r + "mlp.fc2.weight",
                "fc2.bias": r + "mlp.fc2.bias", "ls2": ls("ls2")}
    out.update(_blocks(bb, sd, used, names))
    return out, sd, used, ("radio_model.summary_idxs", m + "reg_token")


def from_dinov2(sd, bb):
    """facebookresearch/dinov2's state dict (dinov2_vitb14_reg4_pretrain.pth; blocks not chunked): the CLS token and its row of
    the table, the 4 registers (no row: prefix_pos 0 for them), the 37 x 37 table, the patch embedding, the layers with their
    layer scales (ls1.gamma, ls2.gamma) and the final norm. The mask token (DINOv2's training only) is not used."""
    sd = sd.get("state_dict", sd.get("model", sd))
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    D = bb.width
    used = {"cls_token", "register_tokens", "pos_embed", "patch_embed.proj.weight", "patch_embed.proj.bias", "norm.weight",
            "norm.bias"}
    pos = sd["pos_embed"].reshape(-1, D)
    reg = sd["register_tokens"].reshape(-1, D)
    out = {"patch_embed.weight": sd["patch_embed.proj.weight"], "patch_embed.bias": sd["patch_embed.proj.bias"],
           "prefix": torch.cat([sd["cls_token"].reshape(1, D), reg]),
           "prefix_pos": torch.cat([pos[:1], torch.zeros_like(reg)]), "table": pos[1:],
           "norm.weight": sd["norm.weight"], "norm.bias": sd["norm.bias"]}

    def names(i):
        r = f"blocks.{i}."
        return {"norm1.weight": r + "norm1.weight", "norm1.bias": r + "norm1.bias", "qkv.weight": r + "attn.qkv.weight",
                "qkv.bias": r + "attn.qkv.bias", "proj.weight": r + "attn.proj.weight", "proj.bias": r + "attn.proj.bias",
                "ls1": r + "ls1.gamma", "norm2.weight": r + "norm2.weight", "norm2.bias": r + "norm2.bias",
                "fc1.weight": r + "mlp.fc1.weight", "fc1.bias": r + "mlp.fc1.bias", "fc2.weight": r + "mlp.fc2.weight",
                "fc2.bias": r + "mlp.fc2.bias", "ls2": r + "ls2.gamma"}
    out.update(_blocks(bb, sd, used, names))
    return out, sd, used, ("mask_token",)


def from_ibot(sd, bb):
    """bytedance/ibot's released backbone (checkpoint_teacher.pth or checkpoint_student.pth: {"state_dict": ...}; "module." and
    "backbone." stripped as ibot's load_pretrained_weights does): the CLS token and its row of the 14 x 14 table, the patch
    embedding, the layers (no layer scales) and the final norm. The projection head (the teacher files' head.*) and the
    masked-image token (masked_embed) are training only and not used."""
    sd = sd.get("state_dict", sd)
    sd = {k.replace("module.", "").replace("backbone.", ""): v for k, v in sd.items()}
    D = bb.width
    used = {"cls_token", "pos_embed", "patch_embed.proj.weight", "patch_embed.proj.bias", "norm.weight", "norm.bias"}
    pos = sd["pos_embed"].reshape(-1, D)
    out = {"patch_embed.weight": sd["patch_embed.proj.weight"], "patch_embed.bias": sd["patch_embed.proj.bias"],
           "prefix": sd["cls_token"].reshape(1, D), "prefix_pos": pos[:1], "table": pos[1:],
           "norm.weight": sd["norm.weight"], "norm.bias": sd["norm.bias"]}

    def names(i):
        r = f"blocks.{i}."
        return {"norm1.weight": r + "norm1.weight", "norm1.bias": r + "norm1.bias", "qkv.weight": r + "attn.qkv.weight",
                "qkv.bias": r + "attn.qkv.bias", "proj.weight": r + "attn.proj.weight", "proj.bias": r + "attn.proj.bias",
                "norm2.weight": r + "norm2.weight", "norm2.bias": r + "norm2.bias", "fc1.weight": r + "mlp.fc1.weight",
                "fc1.bias": r + "mlp.fc1.bias", "fc2.weight": r + "mlp.fc2.weight", "fc2.bias": r + "mlp.fc2.bias"}
    out.update(_blocks(bb, sd, used, names))
    return out, sd, used, ("head.", "masked_embed")


def load(folder, bb):
    """The entry's model from its weights folder (bb.weights in it), frozen and in eval mode."""
    path = Path(folder) / bb.weights
    if not path.exists():
        raise SystemExit(f"{path}: not found. The weights folder of {bb.label} must hold {bb.weights} "
                         f"({bb.url or 'https://huggingface.co/' + bb.repo}; README, \"Other backbones\")")
    if bb.family in ("pe", "dinov2", "ibot"):
        sd = torch.load(path, map_location="cpu", weights_only=True)
    else:
        sd = read_safetensors(path, keep=(lambda k: k.startswith("vision_model.")) if bb.family == "siglip2" else (lambda k: True))
    try:
        out, sd, used, unused = {"pe": from_pe, "siglip2": from_siglip2, "radio": from_radio,
                                 "dinov2": from_dinov2, "ibot": from_ibot}[bb.family](sd, bb)
    except KeyError as e:
        raise SystemExit(f"{path}: not {bb.label}'s weights (no tensor {e}); give the folder of {bb.repo}") from None
    rest = sorted(k for k in sd if k not in used and not k.startswith(unused))
    if rest:
        raise SystemExit(f"{path}: tensors this code does not know: {rest[:8]}{' ...' if len(rest) > 8 else ''}")
    m = ViT(bb)
    try:
        missing, unexpected = m.load_state_dict({k: v.float() for k, v in out.items()}, strict=False)
    except RuntimeError as e:                              # a tensor of another shape: another size of the model
        raise SystemExit(f"{path}: not {bb.label}'s weights ({str(e).splitlines()[-1].strip()}); give the folder of "
                         f"{bb.repo}") from None
    assert not missing and not unexpected, (missing[:5], unexpected[:5])
    for p in m.parameters():
        p.requires_grad_(False)
    return m.eval()


__all__ = ["ViT", "load", "pe_pair_angles", "pairs_to_dims", "rotate_pairs"]
