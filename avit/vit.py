"""Perception Encoder (PE-Spatial), SigLIP 2, C-RADIO, DINOv2 and iBOT in plain PyTorch, without transformers, timm or einops.
These are the backbones other than DINOv3, which is in dinov3.py.

The five models are plain pre-norm ViTs, so one class, ViT, builds all of them. The entry in avit/backbones.py says what
differs between them: the patch size, the prefix tokens, the learned position table and how it is resized, the 2D RoPE of PE,
the LayerNorm after the embedding, the final LayerNorm, the layer scales, the activation and the epsilon of the LayerNorms.

    net = load(folder, entry)            # folder must contain entry.weights. The model is frozen and in eval mode
    out = net(pixels)                    # (B, 3, H, W) normalised with entry.mean and entry.std, H and W multiples of the patch
    out["patch"]                         # (B, H/P * W/P, D), row-major, P = entry.patch: the target, after the final norm
                                         # when the model has one

The weights. ViT uses its own tensor names. Each family has a function (from_pe, from_siglip2, from_radio, from_dinov2,
from_ibot) that maps the names in the official checkpoint to them. Loading is strict, so it stops at any tensor that is
neither used nor listed as unused. To add a plain ViT, write a function like these and add it to load.

Each model follows its official code, including how the patches get their positions:
  PE         perception_models, core/vision_encoder/pe.py and rope.py. A 2D RoPE (pe_pair_angles), with coordinates in
             patches counted from 1. The CLS token is at 0, so it is not rotated. PE also has a table, with a first row for
             the CLS token, which it resizes bilinearly.
  SigLIP 2   transformers, modeling_siglip.py. A table, resized bicubically as interpolate_pos_encoding does.
  C-RADIO    vit_patch_generator.py, radio_model.py and enable_cpe_support.py of C-RADIOv3-B. A table for images up to
             2048 px, resized bilinearly with align_corners=True as the patch generator does at inference. The prefix tokens
             get no position.
  DINOv2     facebookresearch/dinov2, models/vision_transformer.py, layers and hub/backbones.py (the models with registers).
             A table with a first row for the CLS token, resized bicubically with antialiasing, in float32, to a given size.
             The registers get no position, because they are added after the table.
  iBOT       bytedance/ibot, models/vision_transformer.py and utils.load_pretrained_weights. A table with a first row for
             the CLS token, resized bicubically by the scale factor (side + 0.1) / 14 and not to a given size. DINO uses
             this offset against rounding.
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
    """One pre-norm layer: x + ls1 * attention(norm1(x)), then x + ls2 * MLP(norm2(x)). rot: None, or the cos and sin of the
    PE rotation for the last N tokens, each (B or 1, 1, N, head_dim). keep: None, or an attention mask (B, 1, 1, T)."""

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
    """Apply the PE rotation to the last cos.shape[-2] tokens of x (B, H, T, head_dim), with neighbouring dimensions paired.
    The tokens before them (the CLS) are not rotated. The rotation is computed in float32 and cast back to the type of x, as
    apply_rotary_emb in PE does with autocast off."""
    N = cos.shape[-2]
    R = x.shape[2] - N
    y = x[:, :, R:].float()
    y2 = torch.stack((-y[..., 1::2], y[..., 0::2]), -1).flatten(-2)
    return torch.cat([x[:, :, :R], (y * cos + y2 * sin).to(x.dtype)], 2)


def pe_pair_angles(col, row, head_dim, theta):
    """Return the PE angle of each pair: (...) coordinates in patches -> (..., head_dim / 2). With n = head_dim / 4, pairs 0
    to n - 1 rotate with the column and n to 2n - 1 with the row. Pair m rotates by the coordinate times theta^(-(m mod n) / n)."""
    n = head_dim // 4
    f = 1.0 / theta ** (torch.arange(0, 2 * n, 2, device=col.device)[:n].float() / (2 * n))
    return torch.cat([col[..., None].float() * f, row[..., None].float() * f], -1)


def pairs_to_dims(a):
    """Repeat the angle of each pair on its two neighbouring dimensions: (..., n_pairs) angles -> (..., head_dim)."""
    return a.repeat_interleave(2, -1)


class ViT(nn.Module):
    """A ViT built from a registry entry (module docstring). The weights are random until they are loaded."""

    def __init__(s, bb):
        super().__init__()
        D = bb.width
        s.bb = bb
        s.patch_embed = nn.Conv2d(3, D, bb.patch, bb.patch, bias=bb.patch_bias)
        s.prefix = nn.Parameter(torch.zeros(bb.prefix, D)) if bb.prefix else None
        s.table = nn.Parameter(torch.zeros(bb.table ** 2, D)) if bb.table else None
        s.prefix_pos = nn.Parameter(torch.zeros(bb.prefix, D)) if bb.table_cls else None     # the table row of the CLS
        s.ln_pre = nn.LayerNorm(D, eps=bb.eps) if bb.ln_pre else None
        s.layer = nn.ModuleList([Block(bb) for _ in range(bb.depth)])
        s.norm = nn.LayerNorm(D, eps=bb.eps) if bb.final_norm else nn.Identity()

    def table_grid(s, h, w):
        """Return the table resized to an h x w grid with the method of the model (module docstring): (h * w, D). PE and
        SigLIP 2 resize in the type of the table, float32. C-RADIO always resizes in float32, and so does this code."""
        bb, T = s.bb, s.bb.table
        if (h, w) == (T, T):
            return s.table
        t = s.table.view(1, T, T, -1).permute(0, 3, 1, 2)
        if bb.table_resize == "bilinear":
            t = F.interpolate(t, size=(h, w), mode="bilinear", align_corners=False)
        elif bb.table_resize == "bicubic":
            t = F.interpolate(t, size=(h, w), mode="bicubic", align_corners=False)
        elif bb.table_resize == "bicubic_antialias":       # DINOv2 with registers, in float32 as DINOv2 resizes
            t = F.interpolate(t.float(), size=(h, w), mode="bicubic", antialias=True).to(t.dtype)
        elif bb.table_resize == "bicubic_offset":          # DINO and iBOT: by a scale factor, rows by h and columns by w
            t = F.interpolate(t, scale_factor=((h + 0.1) / T, (w + 0.1) / T), mode="bicubic")
            assert t.shape[-2:] == (h, w), (t.shape, h, w)
        else:
            assert bb.table_resize == "bilinear_corners", bb.table_resize
            m = max(h, w)                                  # C-RADIO: to the larger side, then the window of the grid
            t = F.interpolate(t.float(), size=(m, m), mode="bilinear", align_corners=True)[..., :h, :w].to(t.dtype)
        return t.permute(0, 2, 3, 1).reshape(h * w, -1)

    def start(s, p):
        """Put the prefix tokens before the patch tokens p (B, N, D), with their row of the table if they have one. Then apply
        the LayerNorm after the embedding if the model has one (PE)."""
        B = p.shape[0]
        if s.prefix is not None:
            pre = s.prefix + s.prefix_pos if s.prefix_pos is not None else s.prefix
            p = torch.cat([pre[None].expand(B, -1, -1), p], 1)
        return s.ln_pre(p) if s.ln_pre is not None else p

    def rope_grid(s, h, w, device):
        """Return the PE rotation for an h x w grid, with coordinates from 1: cos and sin, each (1, 1, h * w, head_dim)."""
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
    """Read the tensors of a safetensors file whose names pass keep. The file is an 8-byte header length, a JSON header, then
    raw little-endian data. Tensors are read one at a time, so the text model in the SigLIP 2 file is never read."""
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
    """Return the layer tensors under the names of this module. names(i) maps each name of layer i to the official one. A
    tuple of official names is concatenated (the separate q, k and v of SigLIP 2). used collects the official names read."""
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
    """Map the VisionTransformer state dict of PE (perception_models). It can be inside "state_dict" or "weights", or under
    "visual.". Like the other from_ functions, this returns the state dict for this module, the official one, the official
    names that were used, and the prefixes of the names that are unused on purpose."""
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
    """Map the SiglipModel state dict from transformers. Only vision_model.* is used. The text model, the pooling head, the
    logit scale and the logit bias are not used."""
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
    """Map the Hugging Face state dict of C-RADIOv3 (radio_model.*). The embedding in the patch generator is a linear layer on
    patches flattened as channel, row, column, so its weight can be reshaped into a convolution weight. The mean and std of the
    input conditioner are checked against the entry. The register token from timm is not used.
    The layer scales are named ls1.grandma and ls2.grandma in the released file. The LayerScale in C-RADIO (dinov2_arch.py)
    renames gamma from timm, which the Hugging Face loader would otherwise rename. Both names are read, as in C-RADIO."""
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
    """Map the state dict of facebookresearch/dinov2 (dinov2_vitb14_reg4_pretrain.pth, where the blocks are not chunked). The
    CLS token has a row in the table. The 4 registers do not, so their prefix_pos is 0. The mask token is only for training
    DINOv2 and is not used."""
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
    """Map the released backbone of bytedance/ibot (checkpoint_teacher.pth or checkpoint_student.pth: {"state_dict": ...}).
    The prefixes "module." and "backbone." are stripped, as in load_pretrained_weights of ibot. The projection head (head.* in
    the teacher files) and the masked-image token (masked_embed) are only for training and are not used."""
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
    """Load the model of an entry from its weights folder, which must contain bb.weights. It is frozen and in eval mode."""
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
    except RuntimeError as e:                              # a tensor with another shape means weights for another model size
        raise SystemExit(f"{path}: not {bb.label}'s weights ({str(e).splitlines()[-1].strip()}); give the folder of "
                         f"{bb.repo}") from None
    assert not missing and not unexpected, (missing[:5], unexpected[:5])
    for p in m.parameters():
        p.requires_grad_(False)
    return m.eval()


__all__ = ["ViT", "load", "pe_pair_angles", "pairs_to_dims", "rotate_pairs"]
