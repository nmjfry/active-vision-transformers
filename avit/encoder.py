"""The foveated encoder: a backbone's layers (DINOv3 ViT-B/16's by default) run on one glimpse's tokens, one token per box.

The paper's encoder (Encoder(..., head=False), as train_canvas.py builds it). Each box, averaged down to 16 x 16 px, goes through
DINOv3's patch embedding; DINOv3's CLS and 4 register tokens come first. The tokens of a glimpse pass through all 12 layers and the
final norm together, and each token's output is DINOv3's 768 values after the final norm (there is no head). The tokens whose
box lies wholly outside the scene are not computed (Glimpser drops them; the outputs equal those of computing every token and
masking the invalid ones). Each token's RoPE position is its box centre relative to the fixation, in DINOv3's (row, col)
convention, in units of 640 px (fovea.HALF, half the 1280 px field of the pattern), so the tokens of a glimpse always span
[-1, 1] whatever the frame, and a coarse token far from the fixation is placed far away. The CLS and register tokens are not
turned. All 12 layers and the final norm train (at --lr-enc); the patch embedding, CLS and registers do not. In a
checkpoint, "encoder" is FoveatedDINOv3's state dict (keys net.*).

Options (read from a run's arguments by canvas.enc_rope_of):
  rope_size        a 1D RoPE on the box size (off by default): l = log2(side / 16) turns pairs of each head's dimensions by
                   2 pi l / P. "every3": every third of the 32 pairs (2, 5, ..., 29) carries the size rotation only, with 10
                   periods P_k = pmin (pmax / pmin)^(k/9) (2 to 32), and the other 22 keep DINOv3's position rotation; "slow":
                   the 5 slowest pairs of each axis carry it; "add": the size angle with 16 periods is added on all pairs
  rope_ramp        (loading only) every pair's angle is (1 - r) x DINOv3's + r x the size layout's, r set by
                   set_rope_ramp (from the checkpoint's step), so a run starts exactly as DINOv3
  size term        (canvas.Cfg.size_in_enc) the size term (canvas.size_feats and the canvas model's linear layer sz) added
                   to each token's patch embedding before the first layer (Glimpser passes it to Encoder.forward as add=)
  pos_learned      (loading only) Segment This Thing's position encoding in place of RoPE: a learned vector per token of
                   the pattern (pe, (N, 768)) added to the patch embedding before the first layer; every RoPE angle is 0
  pos_scene, pos_corner
                   each token's RoPE position is its centre in the scene, from the scene's centre (or its top left corner),
                   in the same 640 px units, in place of its place from the fixation
Zoom (fovea.py, "Zoom"). A glimpse at zoom z gives each token a box side of 16 x stride x S / side px. DINOv3's position angles
and STT's learned positions belong to the pattern's tokens and do not change with the zoom; the size rotation takes its angles
per glimpse from the boxes' sides (Glimpser passes them as size= for a zoomed glimpse only). The ramp has no zoom path, so a
zoomed glimpse is refused with it.

The glimpse's CLS (Glimpser.cls, Encoder.forward's with_cls=). DINOv3's CLS token passes through the layers with
the glimpse's tokens and its 4 registers; its value after the final norm is computed in every glimpse. With
Glimpser.cls set, it is returned in the glimpse's geometry as g["cls"] (B, D), for the CLS read-out (canvas.ClsReadout,
--cls-out). Nothing else changes: the tokens' features are the same with and without it. DINOv3 backbones only.

Other backbones (avit/backbones.py). Encoder(..., backbone=NAME) runs that model's layers on the tokens, with no head.
DINOv3 ViT-S/16, ViT-L/16 and ViT-H+/16 take FoveatedDINOv3 with their own configs; the others take FoveatedViT
(avit/vit.py). A token's place, for every backbone, comes from the position field: a square of `field` px (default
FIELD, 1280 px: the glimpse's whole field) centred on the fixation, which the backbone sees as its whole image at 16 px a patch
(80 x 80 patches):
  - DINOv3's RoPE: the coordinate in [-1, 1] over the field, (centre - fixation) / (field / 2): the 640 px unit above;
  - PE's RoPE (vit.py): the coordinate in patches counted from 1, (centre - fixation + field / 2) / 16 + 1/2, so the fixation
    is at the field's middle; the CLS token stays at 0, unturned, as in PE;
  - a learned table (PE, SigLIP 2, C-RADIO, DINOv2, iBOT): the table resized to 80 x 80 by the model's own method (vit.ViT.table_grid), then
    read bilinearly at the box's centre, and added to the patch embedding as the model adds its table.
A model with 14 px patches (DINOv2) sees the field as the image it becomes at 14 px for 16 (1120 px, still 80 x 80 patches):
each 16 x 16 px box is resized to 14 x 14 by area averaging before the patch embedding, as the teacher's scene is (teacher.py),
and its place in the field's patches is the same as above, so a 16 px box on the field's 16 px grid gets the table's value of
that patch exactly.
The places are the pattern's, so they do not change with the zoom; the box sides do. With the size rotation every3, PE turns
its own pairs m with m mod 3 = 2 (column pairs 2, 5, 8, 11, 14 and row pairs 17, 20, 23, 26, 29); a backbone without RoPE takes
the size through the learned size term before the first layer. The patch embedding, the prefix tokens, the table and PE's
LayerNorm after the embedding are not trained. Route check (README, "Other backbones"): with field = the scene's side and the
fixation at the scene's centre, a glimpse made of the scene's own 16 px patches (Encoder.forward's ctr=) gives the teacher's map.

Token sets (avit/tokensets.py). A glimpse made of several
fixations, level sets, tilings, splits and merges has boxes that are not the pattern's, so each token's place and size come from
its own box (TokenSetGlimpser; Encoder.forward's ctr= and size=): the place is the box's centre relative to the glimpse's first
fixation, in the resized frame's px, and the size its side in scene px.
  - DINOv3: FoveatedDINOv3.token_angles: DINOv3's angles of the place in units of
    640 px, and the size rotation from the side in its layout. A single pattern at zoom 1 gets the fixed tables' angles. Not
    with STT's learned positions or the ramp, which are tied to the pattern's boxes.
  - The other backbones: FoveatedViT's rotation and table read at the place, as for the pattern; the size term before the first
    layer, from the side, when the model has it.
The canvas's read and write take each token's scene position and side from the token set's geometry, as for the pattern.

The first model's encoder (head=True; loading only): a head (LayerNorm + Linear 768 -> 768) maps each token's final features to
768 values that stand for DINOv3's own feature pooled over the token's box (teacher.pool_teacher); its checkpoints hold the
head as "head" or "enc_head". Glimpser with no encoder gives those pooled features themselves (oracle tokens).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from . import backbones, dinov3, vit
from .canvas import size_feats
from .fovea import FIELD, HALF, foveation_pattern, geometry, on_device, per_scene
from .teacher import pool_teacher

IN_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1) * 255.0
IN_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1) * 255.0


_ON_DEVICE = {}


def normalise_tokens(tok_u8):
    """(B, N, 3, 16, 16) uint8 -> float, ImageNet mean and std (their copies on the tokens' device made once: a copy from the CPU
    waits for the device)."""
    d = str(tok_u8.device)
    if d not in _ON_DEVICE:
        _ON_DEVICE[d] = (IN_MEAN.to(tok_u8.device), IN_STD.to(tok_u8.device))
    mean, std = _ON_DEVICE[d]
    return (tok_u8.float() - mean) / std


class FoveatedDINOv3(torch.nn.Module):
    """DINOv3 with each token at its place in the glimpse. folder: DINOv3's weights (config.json and model.safetensors);
    None: the architecture only (config, default dinov3.VITB16), for weights loaded from a checkpoint. field: the side of
    the position field in px (module docstring, "Other backbones"); check: backbones.check_dinov3_config for the folder."""

    def __init__(self, device, folder=None, fill=False, rope_size=None, rope_pmin=2.0, rope_pmax=32.0, rope_ramp=False,
                 pos_learned=False, config=None, field=FIELD, check=None, bb=None):
        super().__init__()
        if folder:                                       # bb: the backbone's entry, whose weights may not be DINOv3's own files
            self.net = backbones.load_dinov3(bb, folder) if bb is not None else dinov3.load(folder, check)
        else:
            self.net = dinov3.DINOv3(config or dinov3.VITB16).eval().requires_grad_(False)
        self.net.to(device)
        c = self.net.c
        self.H = c["num_attention_heads"]; self.hd = c["hidden_size"] // self.H
        self.R = 1 + c.get("num_register_tokens", 0)                                              # CLS and registers
        half = HALF if field == FIELD else field / 2                                              # the field's half side, px
        self.half = half
        corner, stride = foveation_pattern(fill=fill)                                             # fill: the filled centre
        ctr = corner.float() + 8.0 * stride.float()[:, None] - HALF                                # (N, 2) x, y from the fixation
        pos = torch.stack([ctr[:, 1], ctr[:, 0]], -1) / half                                       # (N, 2) row, col, in 640 px (half the field)
        inv = 1 / c.get("rope_theta", 100.0) ** torch.arange(0, 1, 4 / self.hd, dtype=torch.float32)
        if c.get("rope_periods") is not None:            # the periods a checkpoint stores (dinov3.rope; VGGT-Omega's encoder)
            inv = 1 / torch.tensor(c["rope_periods"], dtype=torch.float32)
        self.register_buffer("inv", inv.to(device), persistent=False)
        ang = (2 * math.pi * pos[..., None] * inv).flatten(1, 2).tile(2)                           # (N, head_dim)
        ang0 = ang                                                                                 # DINOv3's own angles
        self.rope_size, self.ramp = rope_size, bool(rope_ramp)
        self.pe = None
        if pos_learned:                                  # STT's learned positions (module docstring): no RoPE on the tokens
            assert not rope_size, "learned positions: not with the size rotation"
            ang = torch.zeros_like(ang)
            self.pe = torch.nn.Parameter(torch.zeros(len(stride), c["hidden_size"], device=device))
            torch.nn.init.trunc_normal_(self.pe, std=0.02)   # a checkpoint's values replace it
        ang_pos = w_size = None                          # the zoom's per-glimpse size angles (module docstring, "Zoom")
        if rope_size:                                                    # the 1D RoPE on l = log2(side / 16) (module docstring)
            l = torch.log2(stride.float())
            nf = self.hd // 4
            if rope_size == "add":
                per = rope_pmin * (rope_pmax / rope_pmin) ** (torch.arange(nf, dtype=torch.float32) / (nf - 1))
                ang_pos, w_size = ang.clone(), (2 * math.pi / per).expand(2, -1).flatten().tile(2)
                ang = ang + (2 * math.pi * l[:, None, None] / per).expand(-1, 2, -1).flatten(1, 2).tile(2)
            else:
                assert rope_size in ("every3", "slow"), rope_size
                m = torch.arange(self.hd // 2)
                pick = (m % 3 == 2) if rope_size == "every3" else (m % nf >= nf - 5)
                per10 = rope_pmin * (rope_pmax / rope_pmin) ** (torch.arange(10, dtype=torch.float32) / 9)
                a32 = ang[:, : self.hd // 2].clone()
                p32, w32 = a32.clone(), torch.zeros(self.hd // 2)
                p32[:, pick], w32[pick] = 0.0, 2 * math.pi / per10        # the zoom: position on 22 pairs, size on 10
                ang_pos, w_size = p32.tile(2), w32.tile(2)
                a32[:, pick] = 2 * math.pi * l[:, None] / per10[None]   # the size pairs: the size angle in place of position
                ang = a32.tile(2)
        if ang_pos is not None and not rope_ramp:
            self.register_buffer("ang_pos", ang_pos.to(device), persistent=False)
            self.register_buffer("w_size", w_size.to(device), persistent=False)
        self.register_buffer("cos", torch.cos(ang).to(device), persistent=False)
        self.register_buffer("sin", torch.sin(ang).to(device), persistent=False)
        self.rope_r = 1.0
        if rope_ramp:                                                    # start from DINOv3's own angles (module docstring)
            assert rope_size, "the ramp: with rope_size"
            self.register_buffer("ang_start", ang0.to(device), persistent=False)
            self.register_buffer("ang_end", ang.to(device), persistent=False)
            self.cos.copy_(torch.cos(ang0).to(device)); self.sin.copy_(torch.sin(ang0).to(device))
            self.rope_r = 0.0
        # token sets (module docstring, "Token sets"): DINOv3's frequencies and the size rotation's layout, as above, for
        # tokens that are not the pattern's; not with STT's learned positions or the ramp, which are tied to the pattern
        self.tok_ok = not (pos_learned or rope_ramp)
        self.tok_layout = None
        if rope_size and self.tok_ok:
            nf = self.hd // 4
            per = rope_pmin * (rope_pmax / rope_pmin) ** (torch.arange(nf, dtype=torch.float32) / (nf - 1))
            self.register_buffer("tok_per", per.to(device), persistent=False)
            if rope_size == "add":
                self.tok_layout = "add"
            else:
                m = torch.arange(self.hd // 2)
                pick = (m % 3 == 2) if rope_size == "every3" else (m % nf >= nf - 5)
                per10 = rope_pmin * (rope_pmax / rope_pmin) ** (torch.arange(10, dtype=torch.float32) / 9)
                self.register_buffer("tok_pick", pick.to(device), persistent=False)
                self.register_buffer("tok_per10", per10.to(device), persistent=False)
                self.tok_layout = "pairs"

    def set_rope_ramp(self, r):
        """The ramp: every pair's angle (1 - r) x DINOv3's + r x the size layout's, r in [0, 1]."""
        r = float(min(max(r, 0.0), 1.0))
        if r == self.rope_r:
            return
        ang = (1 - r) * self.ang_start + r * self.ang_end
        self.cos.copy_(torch.cos(ang)); self.sin.copy_(torch.sin(ang))
        self.rope_r = r

    def token_angles(self, ctr, side):
        """RoPE angles (B, N, head_dim) of tokens that are not the pattern's (token sets, the route check): ctr (B, N, 2) each
        token's centre (x, y) relative to the reference point in px, side (B, N) its box side in scene px (l = log2(side / 16)
        for the size rotation). The expressions of the fixed tables above, so a token at a pattern box's place and side gets
        that box's angles (up to the last bit: these are computed on the device). The positions are ctr (row first) / 640."""
        assert self.tok_ok, "per-token angles: not with STT's learned positions or the ramp"
        pos = torch.stack([ctr[..., 1], ctr[..., 0]], -1).float() / self.half
        ang = (2 * math.pi * pos[..., None] * self.inv).flatten(-2, -1).tile(2)                 # (B, N, head_dim)
        if self.tok_layout is not None:
            l = torch.log2(side.float() / 16.0)
            if self.tok_layout == "add":
                nf = self.tok_per.shape[0]
                ang = ang + (2 * math.pi * l[..., None, None] / self.tok_per).expand(*l.shape, 2, nf).flatten(-2, -1).tile(2)
            else:
                a32 = ang[..., : self.hd // 2].clone()
                a32[..., self.tok_pick] = 2 * math.pi * l[..., None] / self.tok_per10
                ang = a32.tile(2)
        return ang

    def rope_for(self, size, idx=None):
        """A zoomed glimpse's angles (module docstring, "Zoom"): size (B, N) the boxes' sides in scene px; idx (B, N) each
        token's pattern index when the tokens outside the scene have been dropped. Returns cos, sin (B, N, head_dim)."""
        l = torch.log2(size.float() / 16.0)
        ang = (self.ang_pos[: size.shape[1]][None] if idx is None else self.ang_pos[idx]) + l[..., None] * self.w_size
        return torch.cos(ang), torch.sin(ang)

    def layer(self, L, t, keep, idx=None, rot=None):
        """One DINOv3 layer with this glimpse's positions and key mask; t (B, R + N, 768). idx (B, N): each token's index in
        the pattern, when the tokens outside the scene have been dropped (Glimpser). rot: cos, sin (B, N, head_dim) of a
        zoomed glimpse (rope_for), in place of the fixed tables."""
        B, T, D = t.shape
        a, R = L.attention, self.R
        y = L.norm1(t)
        q, k, v = (f(y).view(B, T, self.H, self.hd).transpose(1, 2) for f in (a.q_proj, a.k_proj, a.v_proj))
        N = T - R
        if rot is not None:                                              # a zoomed glimpse: its own size angles
            cs, sn = rot[0][:, None, :N].to(q.dtype), rot[1][:, None, :N].to(q.dtype)
        elif idx is None:
            cs, sn = self.cos[:N].to(q.dtype), self.sin[:N].to(q.dtype)
        else:                                                            # each kept token's own angles (B, 1, N, head_dim)
            cs, sn = self.cos[idx][:, None].to(q.dtype), self.sin[idx][:, None].to(q.dtype)
        q = torch.cat([q[:, :, :R], q[:, :, R:] * cs + dinov3.rot_half(q[:, :, R:]) * sn], 2)
        k = torch.cat([k[:, :, :R], k[:, :, R:] * cs + dinov3.rot_half(k[:, :, R:]) * sn], 2)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=keep)
        t = t + L.layer_scale1(a.o_proj(o.transpose(1, 2).reshape(B, T, D)))
        return t + L.layer_scale2(L.mlp(L.norm2(t)))


class FoveatedViT(torch.nn.Module):
    """A backbone of avit/vit.py (PE, SigLIP 2, C-RADIO, DINOv2) with each token at its place in the glimpse (module
    docstring, "Other backbones"). bb: its entry; folder: its weights folder, or None (the architecture only, for weights
    loaded from a checkpoint); field: the position field's side in px; rope_size: None or "every3" (RoPE backbones)."""

    def __init__(self, device, bb, folder=None, fill=False, rope_size=None, rope_pmin=2.0, rope_pmax=32.0, field=FIELD):
        super().__init__()
        self.bb = bb
        self.net = (vit.load(folder, bb) if folder else vit.ViT(bb).eval().requires_grad_(False)).to(device)
        self.H, self.hd, self.R = bb.heads, bb.head_dim, bb.prefix
        self.field = float(field)
        self.ramp, self.pe = False, None                                 # (DINOv3's ramp and STT's positions: not here)
        assert not rope_size or (bb.rope and rope_size == "every3"), \
            f"{bb.name}: the size rotation is every3 on a RoPE backbone only (else --size-term --size-in-encoder)"
        self.rope_size = rope_size
        corner, stride = foveation_pattern(fill=fill)
        self.register_buffer("ctr", (corner.float() + 8.0 * stride.float()[:, None] - HALF).to(device), persistent=False)
        self.register_buffer("side", (16.0 * stride.float()).to(device), persistent=False)
        self.register_buffer("pix_mean", (torch.tensor(bb.mean).view(1, 3, 1, 1) * 255.0).to(device), persistent=False)
        self.register_buffer("pix_std", (torch.tensor(bb.std).view(1, 3, 1, 1) * 255.0).to(device), persistent=False)
        if rope_size:                                                    # every third pair: the size, 10 periods
            m = torch.arange(self.hd // 2)
            pick = m % 3 == 2
            per = rope_pmin * (rope_pmax / rope_pmin) ** (torch.arange(int(pick.sum()), dtype=torch.float32) / (int(pick.sum()) - 1))
            self.register_buffer("pick", pick.to(device), persistent=False)
            self.register_buffer("w_size", (2 * math.pi / per).to(device), persistent=False)

    def rotation(self, ctr, side):
        """cos, sin (B, 1, N, head_dim) float32 of tokens at ctr (B, N, 2), x, y px from the fixation, with box sides side
        (B, N) px: PE's angles in the position field (module docstring), the size pairs turned by log2(side / 16) instead."""
        h = self.field / 2
        a = vit.pe_pair_angles((ctr[..., 0] + h) / 16 + 0.5, (ctr[..., 1] + h) / 16 + 0.5, self.hd, self.bb.rope_theta)
        if self.rope_size:
            a = a.clone()
            a[..., self.pick] = torch.log2(side.float() / 16.0)[..., None] * self.w_size
        a = vit.pairs_to_dims(a)
        return torch.cos(a)[:, None], torch.sin(a)[:, None]

    def table_at(self, ctr):
        """(B, N, D) float32: the table as the backbone resizes it for the field (80 x 80 patches at 1280 px), read
        bilinearly at ctr (B, N, 2), x, y px from the fixation; the field's edge value beyond it. The read is made in patch
        units, (centre + field / 2) / 16 - 1/2, so that a centre on a patch centre gets that patch's value exactly (a
        normalised grid_sample read mixes in about 1e-6 of the neighbours, which SigLIP 2 turns into 1e-2 at its output)."""
        n = round(self.field / 16)
        t = self.net.table_grid(n, n).view(n, n, -1)
        u = ((ctr.float() + self.field / 2) / 16 - 0.5).clamp(0, n - 1)                # x, y in patches over the field
        i0 = u.floor().long().clamp(max=n - 2)
        w = u - i0                                                                      # 0 at a patch centre, 1 at the last
        x0, y0, wx, wy = i0[..., 0], i0[..., 1], w[..., :1], w[..., 1:]
        top = t[y0, x0] * (1 - wx) + t[y0, x0 + 1] * wx
        bottom = t[y0 + 1, x0] * (1 - wx) + t[y0 + 1, x0 + 1] * wx
        return top * (1 - wy) + bottom * wy


class Encoder(torch.nn.Module):
    """FoveatedDINOv3 plus the head. unf: train the last unf layers, the final norm and the head;
    0: frozen. The patch embedding, CLS and register tokens are never trained. Returns (B, N, D) float32 (D = 768 for DINOv3
    ViT-B/16). head=False (the
    paper's model): no head, the tokens are the final norm's output. backbone: another backbone (module docstring, "Other
    backbones"; FoveatedViT, or FoveatedDINOv3 with its config), D wide; field: the position field's side in px."""

    def __init__(self, device, unf=0, folder=None, ckpt=None, fill=False, head=True, rope_size=None, rope_pmin=2.0,
                 rope_pmax=32.0, rope_ramp=False, pos_learned=False, backbone=None, field=FIELD, pos_scene=False,
                 pos_corner=False):
        super().__init__()
        # pos_scene: each token's RoPE position in DINOv3's layers
        # is its centre in the scene, from the scene's centre (pos_corner: its top left corner), in place of its place from
        # the fixation. Glimpser gives the centres through forward(ctr=...); nothing else changes. No parameters.
        self.pos_scene, self.pos_corner = bool(pos_scene), bool(pos_corner)
        assert self.pos_scene or not self.pos_corner, "pos_corner: with pos_scene"
        assert not (self.pos_scene and (pos_learned or rope_ramp)), "pos_scene: not with STT's learned positions or the ramp"
        self.bb = bb = backbones.get(backbone)
        if bb.family == "dinov3":
            self.backbone = FoveatedDINOv3(device, folder, fill, rope_size, rope_pmin, rope_pmax, rope_ramp, pos_learned,
                                           config=bb.config, field=field, bb=bb)
        else:
            assert not (rope_ramp or pos_learned or pos_scene), f"{bb.name}: the ramp, STT's learned positions and the scene positions are DINOv3's only"
            self.backbone = FoveatedViT(device, bb, folder, fill, rope_size, rope_pmin, rope_pmax, field)
        D = bb.width
        self.head = torch.nn.Sequential(torch.nn.LayerNorm(D), torch.nn.Linear(D, D)).to(device) if head else None
        if ckpt is not None:                         # an older checkpoint with a head ("head" or "enc_head"), or one without
            ck = torch.load(ckpt, map_location="cpu", weights_only=False) if not isinstance(ckpt, dict) else ckpt
            self.backbone.load_state_dict(ck["encoder"])
            if head:
                self.head.load_state_dict(ck["enc_head"] if "enc_head" in ck else ck["head"])
        self.unf = unf
        if head:
            self.head.requires_grad_(unf > 0)
        if unf:
            for L in self.backbone.net.layer[-unf:]:
                L.requires_grad_(True)
            self.backbone.net.norm.requires_grad_(True)

    def backbone_trainable(self):
        return [p for p in self.backbone.parameters() if p.requires_grad]

    def trainable(self):
        return self.backbone_trainable() + ([p for p in self.head.parameters() if p.requires_grad] if self.head is not None else [])

    def forward(self, tok_u8, valid, add=None, idx=None, size=None, ctr=None, with_cls=False):
        """add (B, N, 768): the size term on the patch embeddings (canvas.Cfg.size_in_enc), or None. idx (B, N): the tokens'
        indices in the pattern when only some of them are given (Glimpser drops those outside the scene), or None. size
        (B, N): the boxes' sides in scene px of a zoomed glimpse (module docstring, "Zoom"), or None for a native one.
        ctr (B, N, 2): tokens that are not the pattern's (token sets, the route check), at these x, y px from the reference
        point, with size their sides in scene px (default 16 px); or None. with_cls: also return the glimpse's CLS (B, D),
        DINOv3's CLS token after the final norm, computed with the glimpse's tokens (module docstring, "The glimpse's CLS")."""
        if not isinstance(self.backbone, FoveatedDINOv3):
            assert not with_cls, f"{self.bb.name}: the glimpse's CLS is read from DINOv3 backbones only"
            return self._forward_vit(tok_u8, valid, add, idx, size, ctr)
        d = self.backbone
        net, R = d.net, d.R
        B, N = valid.shape
        train = torch.is_grad_enabled() and self.unf > 0
        K = len(net.layer) - self.unf                      # the first K layers are frozen
        rot = None
        if ctr is not None:                                # tokens that are not the pattern's (token sets, the route check)
            assert idx is None, "ctr=: every token given (no pattern index)"
            ang = d.token_angles(ctr, size if size is not None else torch.full(ctr.shape[:2], 16.0, device=ctr.device))
            rot = (torch.cos(ang), torch.sin(ang))
        elif size is not None and d.rope_size:             # a zoomed glimpse: the size rotation from its boxes' sides
            assert not d.ramp, "zoom: not with the ramp, which has no zoom path"
            rot = d.rope_for(size, idx)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            with torch.no_grad():
                x = normalise_tokens(tok_u8).flatten(0, 1)
                p = net.embeddings.patch_embeddings(x).view(B, N, -1)
                t = torch.cat([net.embeddings.cls_token.expand(B, -1, -1), net.embeddings.register_tokens.expand(B, -1, -1), p], 1)
                keep = torch.cat([torch.ones(B, R, dtype=torch.bool, device=valid.device), valid], 1)[:, None, None, :]
            if add is not None:                            # the size term before DINOv3 (module docstring)
                t = torch.cat([t[:, :R], t[:, R:] + add.to(t.dtype)], 1)
            if d.pe is not None:                           # STT's learned positions, before DINOv3's first layer
                t = torch.cat([t[:, :R], t[:, R:] + (d.pe[:N][None] if idx is None else d.pe[idx]).to(t.dtype)], 1)
            need = add is not None and torch.is_grad_enabled()   # its gradient needs every layer's activations
            for i, L in enumerate(net.layer):
                need = need or (train and i >= K)
                with torch.set_grad_enabled(need):
                    t = d.layer(L, t, keep, idx, rot)
            with torch.set_grad_enabled(need or train):
                n = net.norm(t)
                f = n[:, R:]
                f = self.head(f) if self.head is not None else f
        return (f.float(), n[:, 0].float()) if with_cls else f.float()

    def _forward_vit(self, tok_u8, valid, add, idx, size, ctr):
        """forward for FoveatedViT (module docstring, "Other backbones"): the patch embedding, the table read at each box's
        centre, the prefix tokens, PE's LayerNorm after the embedding (none of them trained), the size term, then the
        layers with the tokens' rotation (PE) and key mask, and the final norm when the model has one."""
        d, bb = self.backbone, self.bb
        net, R = d.net, d.R
        B, N = valid.shape
        train = torch.is_grad_enabled() and self.unf > 0
        K = len(net.layer) - self.unf                      # the first K layers are frozen
        own = ctr is None                                  # the pattern's tokens: its places, and its sides when native
        if own:
            ctr = d.ctr[:N][None].expand(B, -1, -1) if idx is None else d.ctr[idx]
        if size is None:
            size = (d.side[:N][None].expand(B, -1) if idx is None else d.side[idx]) if own else \
                torch.full((B, N), 16.0, device=valid.device)
        mean, std = d.pix_mean, d.pix_std                  # the normalisation, on the device (made once)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            with torch.no_grad():
                x = tok_u8.float().flatten(0, 1)
                if bb.patch != x.shape[-1]:                # a 14 px model (DINOv2): each 16 px box to 14 px, as the teacher's scene
                    x = F.interpolate(x, size=(bb.patch, bb.patch), mode="area")
                x = (x - mean) / std
                p = net.patch_embed(x).view(B, N, -1)
                if net.table is not None:
                    p = p + d.table_at(ctr)
                t = net.start(p)
                keep = torch.cat([torch.ones(B, R, dtype=torch.bool, device=valid.device), valid], 1)[:, None, None, :]
            if add is not None:                            # the size term before the first layer
                t = torch.cat([t[:, :R], t[:, R:] + add.to(t.dtype)], 1)
            rot = d.rotation(ctr, size) if bb.rope else None
            need = add is not None and torch.is_grad_enabled()
            for i, L in enumerate(net.layer):
                need = need or (train and i >= K)
                with torch.set_grad_enabled(need):
                    t = L(t, rot, keep)
            with torch.set_grad_enabled(need or train):
                f = net.norm(t)[:, R:]
                f = self.head(f) if self.head is not None else f
        return f.float()


class TokenSetGlimpser:
    """One glimpse of a batch on token sets (module docstring, "Token sets"): layouts drawn by
    sampler (a tokensets.Sampler) from the first fixation given, or passed as layouts (one tokensets.Layout per scene). The
    tokens are cut from the boxes (tokensets.tokens) and padded to the batch's largest count with masked tokens. Returns
    features (B, M, D) and the geometry (valid, pos, ctr, size, level). model: the canvas model, whose size term goes into the
    encoder when its Cfg.size_in_enc is set."""

    def __init__(self, encoder, model=None, sampler=None):
        assert encoder is not None, "token sets: with an encoder (not the oracle tokens)"
        d = encoder.backbone
        assert getattr(d, "tok_ok", True), "token sets: not with STT's learned positions or the ramp"
        self.encoder, self.model, self.sampler = encoder, model, sampler
        self.cls = False                                   # also give the glimpse's CLS, as g["cls"] (Glimpser)

    def __call__(self, scenes, fix, t=None, side=None, layouts=None):
        """scenes (B, 3, S, S) uint8; fix (B, 2) the glimpses' first fixations (for the sampler); layouts: one per scene, or
        None to draw them. side: not used (a token set has its own zoom; train_canvas.py refuses --zoom-in-out with --tile)."""
        from . import tokensets
        if layouts is None:
            layouts = self.sampler.draw(fix)
        tok, g, rel, size = tokensets.tokens(scenes, layouts)
        g["pos_gl"] = torch.stack([rel[..., 1], rel[..., 0]], -1) / (scenes.shape[-1] / 2)   # the glimpse's own frame
        if getattr(self.encoder, "pos_scene", False):      # pos_scene: the boxes' centres in the scene, from its centre
            rel = g["ctr"].float() - (0.0 if self.encoder.pos_corner else scenes.shape[-1] / 2)   # (pos_corner: its top left corner)
        m = self.model
        add = m.sz(size_feats(g["size"]).to(m.sz.weight.dtype)) if (m is not None and m.c.size_in_enc) else None
        return with_glimpse_cls(self.encoder(tok, g["valid"], add=add, size=size, ctr=rel, with_cls=self.cls), g, self.cls)


def with_glimpse_cls(out, g, cls):
    """The encoder's output and the geometry: with cls the encoder returned (features, CLS), and the CLS goes into the geometry
    as g["cls"] (B, D) for the CLS read-out (canvas.ClsReadout)."""
    if not cls:
        return out, g
    g["cls"] = out[1]
    return out[0], g


def drop_outside(tok, g, M=None):
    """Only the tokens whose box meets the scene: tok (B, N, 3, 16, 16) and the geometry g (valid (B, N), ...) cut to the
    valid tokens of each glimpse, in pattern order, padded to the batch's largest count M with masked tokens. Returns
    tok (B, M, ...), g, and idx (B, M), each kept token's index in the pattern. The outputs are those of computing all the
    tokens and masking the invalid ones, since a masked token never reaches a valid one or the canvas. M: that count when the
    caller knows it (Glimpser counts it on the CPU), else it is read from the device."""
    valid = g["valid"]
    B, N = valid.shape
    M = max(1, int(valid.sum(1).max())) if M is None else M
    idx = torch.argsort((~valid).to(torch.int8), dim=1, stable=True)[:, :M]
    take = lambda v: torch.gather(v, 1, idx.view(B, M, *([1] * (v.dim() - 2))).expand(B, M, *v.shape[2:]))
    g2 = {k: (take(v) if torch.is_tensor(v) and v.dim() >= 2 and v.shape[:2] == (B, N) else v) for k, v in g.items()}
    return take(tok), g2, idx


class Glimpser:
    """One glimpse of a batch: tokens -> features (B, M, 768) and the glimpse's geometry, for the tokens whose box meets the
    scene only (drop=True, the default; drop_outside): the tokens outside the scene are not computed. drop=False: all N
    tokens, the invalid ones masked (the same outputs, more compute). encoder None: oracle tokens, DINOv3's own
    standardised features pooled over each token's box (needs the scene's teacher features t). model: the canvas model,
    whose size term goes into the encoder when its Cfg.size_in_enc is set."""

    def __init__(self, fov, encoder=None, model=None, drop=True):
        self.fov, self.encoder, self.model, self.drop = fov, encoder, model, drop
        self.cls = False                                   # also give the glimpse's CLS, as g["cls"] (module docstring)

    def __call__(self, scenes, fix, t=None, side=None):
        """side: the glimpse at zoom, on the scene resized to side px (fovea.py, "Zoom"), or a (B,) tensor with one side
        per scene (fovea.py, "Zoom in training"); None: native. fix (and a tensor side) on the CPU: the count of valid tokens is
        taken there (no read from the device), and they go to the device without waiting for it."""
        M, side_tok = None, side
        if fix.device.type == "cpu":
            if self.drop and self.encoder is not None:
                M = max(1, int(self.fov.valid_host(fix, side).sum(1).max()))
            fix = on_device(fix, self.fov.corner.device)
            if per_scene(side) and side.device.type == "cpu":
                side = on_device(side, self.fov.corner.device)     # the tokens read the CPU copy (side_tok), the rest this one
        g = geometry(self.fov, fix, side)
        if self.encoder is None:
            assert self.fov.native(side), "zoom: not with the oracle tokens"
            return pool_teacher(t, self.fov, fix), g
        tok, valid = self.fov.tokens(scenes, fix, side_tok)
        idx = None
        if self.drop:                                      # the tokens outside the scene are not computed
            tok, g, idx = drop_outside(tok, g, M)
            valid = g["valid"]
        size = None if self.fov.native(side) else g["size"]   # a zoomed glimpse: its boxes' sides for the size rotation
        m = self.model
        add = m.sz(size_feats(g["size"]).to(m.sz.weight.dtype)) if (m is not None and m.c.size_in_enc) else None   # the size term before DINOv3 (module docstring)
        if getattr(self.encoder, "pos_scene", False):      # pos_scene: each token's angles from its place in the scene
            half = self.fov.frame.scene / 2                # g["pos"] is (row, col) in [-1, 1] over the scene: x, y px from its centre
            ctr = torch.stack([g["pos"][..., 1], g["pos"][..., 0]], -1).float() * half + (half if self.encoder.pos_corner else 0.0)
            return with_glimpse_cls(self.encoder(tok, valid, add=add, size=g["size"], ctr=ctr, with_cls=self.cls), g, self.cls)
        return with_glimpse_cls(self.encoder(tok, valid, add=add, idx=idx, size=size, with_cls=self.cls), g, self.cls)
