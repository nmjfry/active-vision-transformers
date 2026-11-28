"""VGGT-Omega's encoder as a backbone: the per-frame DINOv3 ViT-L/16 that turns each frame into patch tokens before
VGGT-Omega's alternating frame and global attention (arXiv 2605.15195; facebookresearch/vggt-omega, aggregator.patch_embed).

VGGT-Omega starts it from DINOv3 and trains it with the rest of the model at 0.1 x the base learning rate (2e-5 at the
peak; its training/config/default.yaml). It sees one frame at a time: no token of another frame reaches it, so as a teacher it
is a single-image network like DINOv3 and PE-Spatial, and its patch tokens (x_norm_patchtokens, after its final LayerNorm) are
the targets. The released checkpoints (facebook/VGGT-Omega on Hugging Face, gated) are of the 1B model only; this code uses
vggt_omega_1b_512.pt, trained at about 512 x 512 px of area (the crop's size). Its weights are under the FAIR Noncommercial
Research License, and so are those of a model trained from them.

The architecture is DINOv3's at ViT-L/16 (VITL16): 24 layers of width 1024, 16 heads of 64, GELU MLPs of 4096,
LayerScale, the CLS and 4 register tokens, LayerNorms with eps 1e-5, a final LayerNorm, RoPE with base 100 on patch centres in
[-1, 1]. Its qkv bias is multiplied by a stored mask (VGGT-Omega's LinearKMaskedBias); in vggt_omega_1b_512.pt both are 0, so
the attention has no bias at all, and in any case the key third must come out 0 (dinov3.DINOv3 has no key bias). Two
differences from DINOv3's released models as dinov3.py builds them: the RoPE coordinates are divided by the longer side's patch
count on both axes (normalize_coords "max", dinov3.rope's rope_normalize), not each axis by its own (on a square image the two
are the same); and the RoPE periods are those the checkpoint stores and VGGT-Omega loads with it, DINOv3's rounded to
bfloat16 (1, 1.3359375, 1.78125, ...; up to 0.19% off base 100's, rope_periods in the config). Pixels are normalised with
ImageNet's mean and std, as VGGT-Omega's aggregator does before its encoder.

So the network is dinov3.DINOv3 with VGGT-Omega's weights mapped onto it (map_state):
  cls_token, storage_tokens, mask_token, patch_embed.proj   -> embeddings.cls_token, register_tokens, mask_token, patch_embeddings
  blocks.i.norm1, attn.qkv (split in three), attn.proj, ls1.gamma, norm2, mlp.fc1, mlp.fc2, ls2.gamma
                                                            -> layer.i.norm1, attention.q/k/v_proj, o_proj, layer_scale1, norm2,
                                                               mlp.up_proj, down_proj, layer_scale2
  norm                                                      -> norm
  rope_embed.periods                                        -> checked to be the config's rope_periods (PERIODS)

    net = load(path)    # vggt_omega_1b_512.pt (the whole model: its aggregator.patch_embed.* is taken), or an extract
    out = net(pixels)   # (B, 3, H, W) ImageNet-normalised, H and W multiples of 16
    out["patch"] (B, H/16 * W/16, 1024): VGGT-Omega's x_norm_patchtokens; out["cls"] (B, 1024)

An extract (python -m avit.vggt_omega OUT --src SRC) holds the encoder alone, about 1.2 GB in float32 against the whole
checkpoint's 4.5 GB: {"config", "state_dict" (dinov3.DINOv3's keys), "source": {"file", "sha256", "prefix"}}. With --random in
place of --src it holds DINOv3 ViT-L/16's architecture with random weights ("random": True), for measuring speed and memory only;
load() says so whenever it reads one.
"""
from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path

import torch

from . import dinov3

VITL16 = dict(dinov3.VITB16, hidden_size=1024, intermediate_size=4096, num_attention_heads=16, num_hidden_layers=24)

PREFIX = "aggregator.patch_embed."
_HD = VITL16["hidden_size"] // VITL16["num_attention_heads"]
PERIODS = (100.0 ** (2 * torch.arange(_HD // 4, dtype=torch.float32) / (_HD // 2))).bfloat16().float().tolist()   # as stored
CONFIG = dict(VITL16, rope_normalize="max", rope_periods=PERIODS)      # also the architecture of a trained encoder


def map_state(sd, prefix=PREFIX, c=CONFIG):
    """VGGT-Omega's encoder weights (DINOv3's own layout, under prefix) -> (dinov3.DINOv3's state dict, its config). Checks
    that every tensor of the encoder is used, that the key third of each qkv bias, after its mask, is 0, and that the stored
    RoPE periods are the config's (rope_periods: base 100's rounded to bfloat16), so that an encoder built without the
    checkpoint (build(), a trained run's architecture) turns its tokens as the checkpoint's own does."""
    src = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
    assert src, f"no tensor under {prefix!r}"
    D, L = c["hidden_size"], c["num_hidden_layers"]
    used = set()

    def take(k):
        used.add(k)
        return src[k].float()

    out = {"embeddings.cls_token": take("cls_token").view(1, 1, D),
           "embeddings.register_tokens": take("storage_tokens").view(1, c["num_register_tokens"], D),
           "embeddings.mask_token": take("mask_token").view(1, 1, D),
           "embeddings.patch_embeddings.weight": take("patch_embed.proj.weight"),
           "embeddings.patch_embeddings.bias": take("patch_embed.proj.bias"),
           "norm.weight": take("norm.weight"), "norm.bias": take("norm.bias")}
    for i in range(L):
        a, b = f"blocks.{i}.", f"layer.{i}."
        w, bias = take(a + "attn.qkv.weight"), take(a + "attn.qkv.bias")
        if a + "attn.qkv.bias_mask" in src:                          # the bias as VGGT-Omega's forward uses it
            bias = bias * take(a + "attn.qkv.bias_mask")
        assert not bias[D:2 * D].any(), f"{a}attn.qkv: a key bias after its mask (dinov3.DINOv3 has none)"
        out.update({b + "attention.q_proj.weight": w[:D], b + "attention.k_proj.weight": w[D:2 * D],
                    b + "attention.v_proj.weight": w[2 * D:], b + "attention.q_proj.bias": bias[:D],
                    b + "attention.v_proj.bias": bias[2 * D:],
                    b + "attention.o_proj.weight": take(a + "attn.proj.weight"), b + "attention.o_proj.bias": take(a + "attn.proj.bias"),
                    b + "norm1.weight": take(a + "norm1.weight"), b + "norm1.bias": take(a + "norm1.bias"),
                    b + "norm2.weight": take(a + "norm2.weight"), b + "norm2.bias": take(a + "norm2.bias"),
                    b + "layer_scale1.lambda1": take(a + "ls1.gamma"), b + "layer_scale2.lambda1": take(a + "ls2.gamma"),
                    b + "mlp.up_proj.weight": take(a + "mlp.fc1.weight"), b + "mlp.up_proj.bias": take(a + "mlp.fc1.bias"),
                    b + "mlp.down_proj.weight": take(a + "mlp.fc2.weight"), b + "mlp.down_proj.bias": take(a + "mlp.fc2.bias")})
    c = dict(c)
    if "rope_embed.periods" in src:
        per = take("rope_embed.periods")
        assert per.tolist() == list(c["rope_periods"]), (per[:4], c["rope_periods"][:4])
    left = sorted(set(src) - used)
    assert not left, f"tensors of the encoder not used: {left[:8]}"
    return out, c


def build(c=CONFIG):
    """The architecture without its weights, frozen and in eval mode."""
    return dinov3.DINOv3(dict(c)).eval().requires_grad_(False)


def load(path):
    """The encoder from vggt_omega_1b_512.pt (the whole model) or from an extract, frozen and in eval mode."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if "state_dict" in ck and "config" in ck:                         # an extract
        c, sd = dict(ck["config"]), ck["state_dict"]
        if ck.get("random"):
            print(f"vggt_omega: {path} has RANDOM weights (for speed and memory only)", flush=True)
    else:                                                             # the released checkpoint
        sd, c = map_state(ck)
    m = dinov3.DINOv3(dict(c))
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not missing and not unexpected, (missing[:5], unexpected[:5])
    return m.eval().requires_grad_(False)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def extract(src, out, random=False, seed=0):
    """Write an extract of the encoder (module docstring). random: DINOv3 ViT-L/16's architecture with random weights instead."""
    if random:
        torch.manual_seed(seed)
        m = build()
        for n, p in m.named_parameters():                             # LayerNorms 1 and 0, LayerScale 1e-5 as at the start of
            if n.endswith("lambda1"):                                 # DINOv3's training, the rest small and random
                p.data.fill_(1e-5)
            elif ".norm" in n or n.startswith("norm."):
                p.data.fill_(1.0 if n.endswith("weight") else 0.0)
            else:
                p.data.normal_(0, 0.02)
        ck = {"config": CONFIG, "state_dict": m.state_dict(), "random": True, "source": {"file": None, "seed": seed}}
    else:
        sd, c = map_state(torch.load(src, map_location="cpu", weights_only=True))
        ck = {"config": c, "state_dict": sd, "source": {"file": Path(src).name, "sha256": sha256(src), "prefix": PREFIX}}
    torch.save(ck, out)
    n = sum(v.numel() for v in ck["state_dict"].values())
    print(f"{out}: {n / 1e6:.1f} M parameters{' (random)' if random else ''}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="An extract of VGGT-Omega's encoder (module docstring).")
    ap.add_argument("out")
    ap.add_argument("--src", default="", help="vggt_omega_1b_512.pt")
    ap.add_argument("--random", action="store_true", help="random weights, for measuring speed and memory only")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    assert bool(a.src) != a.random, "give --src or --random"
    extract(a.src, a.out, random=a.random, seed=a.seed)
    assert math.isfinite(sum(float(v.float().abs().sum()) for v in load(a.out).state_dict().values()))
