"""The VGGT-Omega encoder as a backbone.

VGGT-Omega (arXiv 2605.15195; facebookresearch/vggt-omega) turns each frame into patch tokens with a DINOv3 ViT-L/16, before
its alternating frame and global attention. This encoder (aggregator.patch_embed) gets one frame at a time and never sees
tokens from another frame. As a teacher it is therefore a single-image network, like DINOv3 and PE-Spatial. The target is its
patch tokens after the final LayerNorm (x_norm_patchtokens).

Only checkpoints of the 1B model are released (facebook/VGGT-Omega on Hugging Face, gated). This code uses
vggt_omega_1b_512.pt, which was trained at about 512 x 512 px of area. The weights are under the FAIR Noncommercial Research
License, and so are the weights of a model trained from them.

The network is dinov3.DINOv3 at ViT-L/16 (VITL16), with the VGGT-Omega weights mapped onto it (map_state). It differs in two
ways from the released DINOv3 models that dinov3.py builds:
  - The RoPE coordinates of both axes are divided by the patch count of the longer side, not each axis by its own
    (rope_normalize "max" in dinov3.rope). On a square image the two are the same.
  - The RoPE periods come from the checkpoint. They are the DINOv3 periods rounded to bfloat16 (rope_periods in the config).
VGGT-Omega multiplies its qkv bias by a stored mask (LinearKMaskedBias). dinov3.DINOv3 has no key bias, so the key third of
the masked bias must be 0, and map_state checks this. In vggt_omega_1b_512.pt the bias and the mask are both 0.

    net = load(path)    # vggt_omega_1b_512.pt (the whole model, of which aggregator.patch_embed.* is taken), or an extract
    out = net(pixels)   # (B, 3, H, W) ImageNet-normalised, H and W multiples of 16
    out["patch"]        # (B, H/16 * W/16, 1024): VGGT-Omega's x_norm_patchtokens
    out["cls"]          # (B, 1024)

An extract contains only the encoder (about 1.2 GB in float32, against 4.5 GB for the whole checkpoint). To write one:

    python -m avit.vggt_omega OUT --src SRC

The extract is a dict: {"config", "state_dict" (the keys of dinov3.DINOv3), "source": {"file", "sha256", "prefix"}}. Use
--random in place of --src to write the architecture with random weights ("random": True). Use such a file only to measure
speed and memory. load prints a note whenever it reads one.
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
# the RoPE periods as stored in the checkpoint
PERIODS = (100.0 ** (2 * torch.arange(_HD // 4, dtype=torch.float32) / (_HD // 2))).bfloat16().float().tolist()
CONFIG = dict(VITL16, rope_normalize="max", rope_periods=PERIODS)      # also the configuration of a trained encoder


def map_state(sd, prefix=PREFIX, c=CONFIG):
    """Map the VGGT-Omega encoder weights, which are under prefix in sd, to the state dict of dinov3.DINOv3. Returns the state
    dict and its config. Three things are checked. Every tensor of the encoder is used. The key third of each qkv bias is 0
    after its mask. The stored RoPE periods equal rope_periods in the config (those of base 100, rounded to bfloat16). An
    encoder built without the checkpoint (build, or a trained run) then rotates its tokens like the encoder in the checkpoint."""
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
        if a + "attn.qkv.bias_mask" in src:                          # the bias as used in the VGGT-Omega forward pass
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
    """Build the architecture without the weights, frozen and in eval mode."""
    return dinov3.DINOv3(dict(c)).eval().requires_grad_(False)


def load(path):
    """Load the encoder from vggt_omega_1b_512.pt (the whole model) or from an extract, frozen and in eval mode."""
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
    """Write an extract of the encoder to out (module docstring). random: write the architecture with random weights instead."""
    if random:
        torch.manual_seed(seed)
        m = build()
        for n, p in m.named_parameters():                             # LayerNorms at 1 and 0 and LayerScale at 1e-5, as at the
            if n.endswith("lambda1"):                                 # start of DINOv3's training. The rest is small and random.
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
    ap = argparse.ArgumentParser(description="Write an extract of the VGGT-Omega encoder (see the module docstring).")
    ap.add_argument("out", help="extract file to write")
    ap.add_argument("--src", default="", help="released checkpoint (vggt_omega_1b_512.pt)")
    ap.add_argument("--random", action="store_true", help="write random weights, only for measuring speed and memory")
    ap.add_argument("--seed", type=int, default=0, help="seed for --random (default: 0)")
    a = ap.parse_args()
    assert bool(a.src) != a.random, "give --src or --random"
    extract(a.src, a.out, random=a.random, seed=a.seed)
    assert math.isfinite(sum(float(v.float().abs().sum()) for v in load(a.out).state_dict().values()))
