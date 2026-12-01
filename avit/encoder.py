"""The foveated encoder. It runs the layers of a pretrained backbone on the tokens of one glimpse.

The encoder is the student in the README. It is a copy of the teacher (DINOv3 ViT-B/16 by default), fine-tuned to work on
foveated tokens. train_canvas.py builds it as Encoder(..., head=False). Each box of the glimpse is averaged down to 16 x 16 px
and passed through the DINOv3 patch embedding. The DINOv3 CLS and register tokens come first. All tokens of a glimpse go through
every layer and the final norm together. The output for a token is its value after the final norm. There is no head.

Tokens whose box is completely outside the scene are not computed. Glimpser drops them. The outputs are the same as when every
token is computed and the invalid ones are masked.

The RoPE position of a token is its box centre relative to the fixation, in (row, col) order as in DINOv3. The unit is 640 px
(fovea.HALF), half the field of the pattern. The tokens of a glimpse therefore span [-1, 1] in every frame, and a coarse token
far from the fixation is placed far away. The CLS and register tokens are not rotated.

Every layer and the final norm are trained, at --lr-enc. The patch embedding, the CLS token and the registers are not trained.
In a checkpoint, "encoder" is FoveatedDINOv3's state dict (keys net.*).

Options. canvas.enc_rope_of reads them from the arguments of a run.
  rope_size        A 1D RoPE on the box size (off by default). With l = log2(side / 16), pairs of dimensions in each head are
                   rotated by 2 pi l / P.
                     "every3"  Every third pair (2, 5, 8, ...) carries only the size rotation. Its periods go from 2 to 32, P_k
                               = pmin (pmax / pmin)^(k/9). The other pairs keep the DINOv3 position rotation.
                     "slow"    The 5 slowest pairs of each axis carry it.
                     "add"     The size angle is added on all pairs.
  rope_ramp        (loading only) The angle of every pair is (1 - r) x the DINOv3 angle + r x the angle of the size layout.
                   set_rope_ramp sets r from the checkpoint's step, so a run starts exactly as DINOv3.
  size term        (canvas.Cfg.size_in_enc) The size term is added to each token's patch embedding before the first layer. It is
                   canvas.size_feats mapped by the linear layer sz of the canvas model. Glimpser passes it to Encoder.forward as
                   add=.
  pos_learned      (loading only) Segment This Thing's position encoding in place of RoPE. A learned vector per token of the
                   pattern (pe, (N, 768)) is added to the patch embedding before the first layer. Every RoPE angle is 0.
  pos_scene, pos_corner
                   The RoPE position of a token is its centre in the scene, measured from the centre of the scene (pos_corner:
                   from the top left corner), in the same 640 px units. This replaces its place relative to the fixation.

Zoom (fovea.py, "Zoom"). At zoom, each token's box has side 16 x stride x S / side px. The DINOv3 position angles and STT's
learned positions belong to the tokens of the pattern and do not change with the zoom. The size rotation takes its angles per
glimpse from the box sides. Glimpser passes these as size=, for a zoomed glimpse only. The ramp has no zoom path, so a zoomed
glimpse is refused with it.

The glimpse's CLS (Glimpser.cls, with_cls= of Encoder.forward). The DINOv3 CLS token goes through the layers with the tokens of
the glimpse and the registers, so its value after the final norm is computed in every glimpse. With Glimpser.cls set, it is
returned in the geometry of the glimpse as g["cls"] (B, D), for the CLS read-out (canvas.ClsReadout, --cls-out). Nothing else
changes. The token features are the same with and without it. This works with DINOv3 backbones only.

Other backbones (backbones.py). Encoder(..., backbone=NAME) runs the layers of that model on the tokens, with no head. DINOv3
ViT-S/16, ViT-L/16 and ViT-H+/16 use FoveatedDINOv3 with their own configs. The others use FoveatedViT (vit.py).

For every backbone, the place of a token comes from the position field. This is a square of `field` px centred on the fixation
(default FIELD, 1280 px, the whole field of the glimpse). The backbone sees it as its whole image at 16 px per patch, which is
80 x 80 patches.
  - DINOv3 RoPE: the coordinate in [-1, 1] over the field, (centre - fixation) / (field / 2). This is the 640 px unit above.
  - PE RoPE (vit.py): the coordinate in patches counted from 1, (centre - fixation + field / 2) / 16 + 1/2, so the fixation is
    at the middle of the field. The CLS token stays at 0 and is not rotated, as in PE.
  - A learned table (PE, SigLIP 2, C-RADIO, DINOv2, iBOT): the table is resized to 80 x 80 by the model's own method
    (vit.ViT.table_grid) and read bilinearly at the centre of the box. The value is added to the patch embedding in the same way
    as the model adds its table.
A model with 14 px patches (DINOv2) sees the field scaled by 14 / 16, which is an image of 1120 px and still 80 x 80 patches.
Each 16 x 16 px box is resized to 14 x 14 by area averaging before the patch embedding, as the scene is for the teacher
(teacher.py). Its place in the patches of the field is the same as above. A 16 px box on the 16 px grid of the field therefore
gets exactly the table value of that patch.

The places belong to the pattern, so they do not change with the zoom. The box sides do. With the size rotation every3, PE
rotates its own pairs m with m mod 3 = 2. A backbone without RoPE gets the size through the learned size term before the first
layer. The patch embedding, the prefix tokens, the table and the LayerNorm that PE has after the embedding are not trained.

Route check, for a new backbone (README, "Other backbones"). Set field to the side of the scene and put the fixation at the
centre of the scene. A glimpse made of the 16 px patches of the scene itself (ctr= of Encoder.forward) then gives the teacher's
map.

Token sets (tokensets.py). A glimpse can be made of several fixations, level sets, tilings, splits and merges, or of boxes that
you give. Its boxes are then not those of the pattern, so each token's place and size come from its own box (TokenSetGlimpser,
ctr= and size= of Encoder.forward). The place is the box centre relative to the first fixation of the glimpse, in px of the
resized scene. The size is the box side in scene px.
  - DINOv3: FoveatedDINOv3.token_angles gives the DINOv3 angles of the place in units of 640 px, and the size rotation from the
    side in its layout. A single pattern at zoom 1 gets the angles of the fixed tables. Token sets do not work with STT's
    learned positions or the ramp, because these are tied to the boxes of the pattern.
  - The other backbones: the rotation and the table of FoveatedViT are read at the place, as for the pattern. The size term is
    added before the first layer, from the side, when the model has it.
The read and the write of the canvas take each token's scene position and side from the geometry of the token set, as for the
pattern.

The encoder of the first model (head=True, loading only). A head (LayerNorm + Linear 768 -> 768) maps each token's final
features to 768 values that stand for the DINOv3 feature pooled over the token's box (teacher.pool_teacher). Its checkpoints
hold the head as "head" or "enc_head". Glimpser with no encoder gives those pooled features themselves (oracle tokens).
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
    """Normalise tokens (B, N, 3, 16, 16) uint8 with the ImageNet mean and std, and return them as float. The mean and std are
    copied to the device of the tokens once, because a copy from the CPU waits for the device."""
    d = str(tok_u8.device)
    if d not in _ON_DEVICE:
        _ON_DEVICE[d] = (IN_MEAN.to(tok_u8.device), IN_STD.to(tok_u8.device))
    mean, std = _ON_DEVICE[d]
    return (tok_u8.float() - mean) / std


class FoveatedDINOv3(torch.nn.Module):
    """DINOv3 with each token at its place in the glimpse.

    folder: the DINOv3 weights (config.json and model.safetensors). None builds the architecture only (config, default
    dinov3.VITB16), for weights loaded from a checkpoint. field: the side of the position field in px (module docstring, "Other
    backbones"). check: backbones.check_dinov3_config for the folder."""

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
        pos = torch.stack([ctr[:, 1], ctr[:, 0]], -1) / half                                       # (N, 2) row, col, in units of half the field
        inv = 1 / c.get("rope_theta", 100.0) ** torch.arange(0, 1, 4 / self.hd, dtype=torch.float32)
        if c.get("rope_periods") is not None:            # the periods a checkpoint stores (dinov3.rope, VGGT-Omega's encoder)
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
        ang_pos = w_size = None                          # size angles per glimpse, for the zoom (module docstring, "Zoom")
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
                p32[:, pick], w32[pick] = 0.0, 2 * math.pi / per10        # zoom: position on the other pairs, size on these
                ang_pos, w_size = p32.tile(2), w32.tile(2)
                a32[:, pick] = 2 * math.pi * l[:, None] / per10[None]   # the size pairs: the size angle in place of position
                ang = a32.tile(2)
        if ang_pos is not None and not rope_ramp:
            self.register_buffer("ang_pos", ang_pos.to(device), persistent=False)
            self.register_buffer("w_size", w_size.to(device), persistent=False)
        self.register_buffer("cos", torch.cos(ang).to(device), persistent=False)
        self.register_buffer("sin", torch.sin(ang).to(device), persistent=False)
        self.rope_r = 1.0
        if rope_ramp:                                                    # start from the DINOv3 angles (module docstring)
            assert rope_size, "the ramp: with rope_size"
            self.register_buffer("ang_start", ang0.to(device), persistent=False)
            self.register_buffer("ang_end", ang.to(device), persistent=False)
            self.cos.copy_(torch.cos(ang0).to(device)); self.sin.copy_(torch.sin(ang0).to(device))
            self.rope_r = 0.0
        # Token sets (module docstring, "Token sets"). Tokens that are not from the pattern use the DINOv3 frequencies and
        # the layout of the size rotation, as above. They do not work with STT's learned positions or the ramp, which are
        # tied to the pattern.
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
        """Set the ramp. The angle of every pair becomes (1 - r) x the DINOv3 angle + r x the angle of the size layout, r in [0,
        1]."""
        r = float(min(max(r, 0.0), 1.0))
        if r == self.rope_r:
            return
        ang = (1 - r) * self.ang_start + r * self.ang_end
        self.cos.copy_(torch.cos(ang)); self.sin.copy_(torch.sin(ang))
        self.rope_r = r

    def token_angles(self, ctr, side):
        """Return the RoPE angles (B, N, head_dim) of tokens that are not from the pattern (token sets, the route check).

        ctr (B, N, 2): each token's centre (x, y) relative to the reference point, in px. side (B, N): each token's box side in
        scene px, which gives l = log2(side / 16) for the size rotation. The positions are ctr (row first) / half the field
        (640). The expressions are the same as for the fixed tables above, so a token with the place and side of a pattern box
        gets the angles of that box. They agree up to the last bit, because these are computed on the device."""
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
        """Return the angles of a zoomed glimpse (module docstring, "Zoom") as cos, sin (B, N, head_dim). size (B, N): the box
        sides in scene px. idx (B, N): each token's pattern index, when the tokens outside the scene have been dropped."""
        l = torch.log2(size.float() / 16.0)
        ang = (self.ang_pos[: size.shape[1]][None] if idx is None else self.ang_pos[idx]) + l[..., None] * self.w_size
        return torch.cos(ang), torch.sin(ang)

    def layer(self, L, t, keep, idx=None, rot=None):
        """Run one DINOv3 layer with the positions and key mask of this glimpse. t is (B, R + N, D). idx (B, N): each token's
        index in the pattern, when the tokens outside the scene have been dropped (Glimpser). rot: cos, sin (B, N, head_dim)
        of a zoomed glimpse (rope_for), used in place of the fixed tables."""
        B, T, D = t.shape
        a, R = L.attention, self.R
        y = L.norm1(t)
        q, k, v = (f(y).view(B, T, self.H, self.hd).transpose(1, 2) for f in (a.q_proj, a.k_proj, a.v_proj))
        N = T - R
        if rot is not None:                                              # a zoomed glimpse: its own size angles
            cs, sn = rot[0][:, None, :N].to(q.dtype), rot[1][:, None, :N].to(q.dtype)
        elif idx is None:
            cs, sn = self.cos[:N].to(q.dtype), self.sin[:N].to(q.dtype)
        else:                                                            # the angles of each kept token (B, 1, N, head_dim)
            cs, sn = self.cos[idx][:, None].to(q.dtype), self.sin[idx][:, None].to(q.dtype)
        q = torch.cat([q[:, :, :R], q[:, :, R:] * cs + dinov3.rot_half(q[:, :, R:]) * sn], 2)
        k = torch.cat([k[:, :, :R], k[:, :, R:] * cs + dinov3.rot_half(k[:, :, R:]) * sn], 2)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=keep)
        t = t + L.layer_scale1(a.o_proj(o.transpose(1, 2).reshape(B, T, D)))
        return t + L.layer_scale2(L.mlp(L.norm2(t)))


class FoveatedViT(torch.nn.Module):
    """A backbone from vit.py (PE, SigLIP 2, C-RADIO, DINOv2, iBOT) with each token at its place in the glimpse (module
    docstring, "Other backbones").

    bb: the registry entry of the backbone. folder: its weights folder, or None to build the architecture only, for weights
    loaded from a checkpoint. field: the side of the position field in px. rope_size: None or "every3" (RoPE backbones)."""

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
        if rope_size:                                                    # every third pair carries the size
            m = torch.arange(self.hd // 2)
            pick = m % 3 == 2
            per = rope_pmin * (rope_pmax / rope_pmin) ** (torch.arange(int(pick.sum()), dtype=torch.float32) / (int(pick.sum()) - 1))
            self.register_buffer("pick", pick.to(device), persistent=False)
            self.register_buffer("w_size", (2 * math.pi / per).to(device), persistent=False)

    def rotation(self, ctr, side):
        """Return cos, sin (B, 1, N, head_dim) float32 of the rotation of the tokens. ctr (B, N, 2): x, y in px from the
        fixation. side (B, N): the box sides in px. The angles are the PE angles in the position field (module docstring).
        With rope_size the size pairs are rotated by log2(side / 16) instead."""
        h = self.field / 2
        a = vit.pe_pair_angles((ctr[..., 0] + h) / 16 + 0.5, (ctr[..., 1] + h) / 16 + 0.5, self.hd, self.bb.rope_theta)
        if self.rope_size:
            a = a.clone()
            a[..., self.pick] = torch.log2(side.float() / 16.0)[..., None] * self.w_size
        a = vit.pairs_to_dims(a)
        return torch.cos(a)[:, None], torch.sin(a)[:, None]

    def table_at(self, ctr):
        """Return (B, N, D) float32, the table read at ctr. The table is resized for the field in the same way as the backbone
        resizes it, and read bilinearly. ctr (B, N, 2): x, y in px from the fixation. Beyond the field, the value at the edge
        of the field is used.

        The read is made in patch units, (centre + field / 2) / 16 - 1/2, so that a centre on a patch centre gets exactly the
        value of that patch. A normalised grid_sample read mixes in about 1e-6 of the neighbours, which SigLIP 2 turns into 1e-2
        at its output."""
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
    """The encoder of a glimpse. It is a foveated backbone, plus the head when head=True (the first model). Returns (B, N, D)
    float32.

    unf: train the last unf layers, the final norm and the head. 0 means frozen. The patch embedding, the CLS token and the
    register tokens are never trained. head: False for the model in the paper, whose tokens are the output of the final norm.
    backbone: another backbone (module docstring, "Other backbones"), D wide. It is run by FoveatedViT, or by FoveatedDINOv3
    with its config. field: the side of the position field in px."""

    def __init__(self, device, unf=0, folder=None, ckpt=None, fill=False, head=True, rope_size=None, rope_pmin=2.0,
                 rope_pmax=32.0, rope_ramp=False, pos_learned=False, backbone=None, field=FIELD, pos_scene=False,
                 pos_corner=False):
        super().__init__()
        # pos_scene: the RoPE position of a token in the DINOv3 layers is its centre in the scene, measured from the centre
        # of the scene (pos_corner: from the top left corner). This replaces its place relative to the fixation. Glimpser
        # passes the centres through forward(ctr=...). Nothing else changes, and there are no parameters.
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
        """Return the features of the tokens of a glimpse, (B, N, D) float32. tok_u8 (B, N, 3, 16, 16) uint8: the tokens. valid
        (B, N) bool.

        add (B, N, D): the size term to add to the patch embeddings (canvas.Cfg.size_in_enc), or None.
        idx (B, N): the indices of the tokens in the pattern when only some of them are given, or None. Glimpser drops the
        tokens outside the scene.
        size (B, N): the box sides in scene px for a zoomed glimpse (module docstring, "Zoom"), or None for a native one.
        ctr (B, N, 2): for tokens that are not from the pattern (token sets, the route check), their x, y in px from the
        reference point, or None. size then gives their sides in scene px (default 16 px).
        with_cls: also return the CLS of the glimpse (B, D). This is the DINOv3 CLS token after the final norm, computed
        together with the tokens of the glimpse (module docstring, "The glimpse's CLS")."""
        if not isinstance(self.backbone, FoveatedDINOv3):
            assert not with_cls, f"{self.bb.name}: the glimpse's CLS is read from DINOv3 backbones only"
            return self._forward_vit(tok_u8, valid, add, idx, size, ctr)
        d = self.backbone
        net, R = d.net, d.R
        B, N = valid.shape
        train = torch.is_grad_enabled() and self.unf > 0
        K = len(net.layer) - self.unf                      # the first K layers are frozen
        rot = None
        if ctr is not None:                                # tokens that are not from the pattern (token sets, the route check)
            assert idx is None, "ctr=: every token given (no pattern index)"
            ang = d.token_angles(ctr, size if size is not None else torch.full(ctr.shape[:2], 16.0, device=ctr.device))
            rot = (torch.cos(ang), torch.sin(ang))
        elif size is not None and d.rope_size:             # a zoomed glimpse: the size rotation from its box sides
            assert not d.ramp, "zoom: not with the ramp, which has no zoom path"
            rot = d.rope_for(size, idx)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=tok_u8.is_cuda):
            with torch.no_grad():
                x = normalise_tokens(tok_u8).flatten(0, 1)
                p = net.embeddings.patch_embeddings(x).view(B, N, -1)
                t = torch.cat([net.embeddings.cls_token.expand(B, -1, -1), net.embeddings.register_tokens.expand(B, -1, -1), p], 1)
                keep = torch.cat([torch.ones(B, R, dtype=torch.bool, device=valid.device), valid], 1)[:, None, None, :]
            if add is not None:                            # the size term before DINOv3 (module docstring)
                t = torch.cat([t[:, :R], t[:, R:] + add.to(t.dtype)], 1)
            if d.pe is not None:                           # STT's learned positions, before the first DINOv3 layer
                t = torch.cat([t[:, :R], t[:, R:] + (d.pe[:N][None] if idx is None else d.pe[idx]).to(t.dtype)], 1)
            need = add is not None and torch.is_grad_enabled()   # its gradient needs the activations of every layer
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
        """Run forward for FoveatedViT (module docstring, "Other backbones"). The parts that are not trained come first: the
        patch embedding, the table read at the centre of each box, the prefix tokens and the LayerNorm that PE has after the
        embedding. Then come the size term, the layers with the rotation of the tokens (PE) and the key mask, and the final
        norm when the model has one."""
        d, bb = self.backbone, self.bb
        net, R = d.net, d.R
        B, N = valid.shape
        train = torch.is_grad_enabled() and self.unf > 0
        K = len(net.layer) - self.unf                      # the first K layers are frozen
        own = ctr is None                                  # tokens of the pattern: use its places, and its sides when native
        if own:
            ctr = d.ctr[:N][None].expand(B, -1, -1) if idx is None else d.ctr[idx]
        if size is None:
            size = (d.side[:N][None].expand(B, -1) if idx is None else d.side[idx]) if own else \
                torch.full((B, N), 16.0, device=valid.device)
        mean, std = d.pix_mean, d.pix_std                  # the normalisation, on the device (made once)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=tok_u8.is_cuda):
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
    """Take one glimpse of a batch with token sets (module docstring, "Token sets"). Returns the features (B, M, D) and the
    geometry (valid, pos, ctr, size, level).

    The layouts are drawn by sampler (a tokensets.Sampler) from the first fixation given, or passed as layouts, one
    tokensets.Layout per scene. The tokens are cut from the boxes (tokensets.tokens) and padded with masked tokens to the
    largest count in the batch. model: the canvas model. Its size term is added in the encoder when its Cfg.size_in_enc is set."""

    def __init__(self, encoder, model=None, sampler=None):
        assert encoder is not None, "token sets: with an encoder (not the oracle tokens)"
        d = encoder.backbone
        assert getattr(d, "tok_ok", True), "token sets: not with STT's learned positions or the ramp"
        self.encoder, self.model, self.sampler = encoder, model, sampler
        self.cls = False                                   # also return the CLS of the glimpse, as g["cls"] (Glimpser)

    def __call__(self, scenes, fix, t=None, side=None, layouts=None):
        """scenes (B, 3, S, S) uint8. fix (B, 2): each glimpse's first fixation, for the sampler. layouts: one per scene, or
        None to draw them. side: not used, because a token set has its own zoom (train_canvas.py refuses --zoom-in-out with
        --tile)."""
        from . import tokensets
        if layouts is None:
            layouts = self.sampler.draw(fix)
        tok, g, rel, size = tokensets.tokens(scenes, layouts)
        g["pos_gl"] = torch.stack([rel[..., 1], rel[..., 0]], -1) / (scenes.shape[-1] / 2)   # the glimpse's own frame
        if getattr(self.encoder, "pos_scene", False):      # pos_scene: the box centres in the scene, from its centre
            rel = g["ctr"].float() - (0.0 if self.encoder.pos_corner else scenes.shape[-1] / 2)   # (pos_corner: its top left corner)
        m = self.model
        add = m.sz(size_feats(g["size"]).to(m.sz.weight.dtype)) if (m is not None and m.c.size_in_enc) else None
        return with_glimpse_cls(self.encoder(tok, g["valid"], add=add, size=size, ctr=rel, with_cls=self.cls), g, self.cls)


def with_glimpse_cls(out, g, cls):
    """Return the output of the encoder and the geometry. With cls, the encoder returned (features, CLS), and the CLS is put in
    the geometry as g["cls"] (B, D), for the CLS read-out (canvas.ClsReadout)."""
    if not cls:
        return out, g
    g["cls"] = out[1]
    return out[0], g


def drop_outside(tok, g, M=None):
    """Keep only the tokens whose box overlaps the scene.

    tok (B, N, 3, 16, 16) and the geometry g (valid (B, N), ...) are cut to the valid tokens of each glimpse, in pattern order.
    They are padded with masked tokens to M, the largest count in the batch. Returns tok (B, M, ...), g, and idx (B, M), each
    kept token's index in the pattern. The outputs are the same as when all tokens are computed and the invalid ones are masked,
    because a masked token never reaches a valid one or the canvas. M: pass the count when you know it (Glimpser counts it on
    the CPU). Otherwise it is read from the device."""
    valid = g["valid"]
    B, N = valid.shape
    M = max(1, int(valid.sum(1).max())) if M is None else M
    idx = torch.argsort((~valid).to(torch.int8), dim=1, stable=True)[:, :M]
    take = lambda v: torch.gather(v, 1, idx.view(B, M, *([1] * (v.dim() - 2))).expand(B, M, *v.shape[2:]))
    g2 = {k: (take(v) if torch.is_tensor(v) and v.dim() >= 2 and v.shape[:2] == (B, N) else v) for k, v in g.items()}
    return take(tok), g2, idx


class Glimpser:
    """Take one glimpse of a batch: tokens -> features (B, M, D) and the geometry of the glimpse.

    drop=True (the default) computes only the tokens whose box overlaps the scene (drop_outside). drop=False computes all N
    tokens and masks the invalid ones, which gives the same outputs for more compute. encoder None gives oracle tokens, the
    standardised DINOv3 features pooled over each token's box. This needs t, the teacher features of the scene. model: the
    canvas model. Its size term is added in the encoder when its Cfg.size_in_enc is set."""

    def __init__(self, fov, encoder=None, model=None, drop=True):
        self.fov, self.encoder, self.model, self.drop = fov, encoder, model, drop
        self.cls = False                                   # also return the CLS of the glimpse, as g["cls"] (module docstring)

    def __call__(self, scenes, fix, t=None, side=None):
        """side: take the glimpse at zoom, from the scene resized to side px (fovea.py, "Zoom"). It can be a (B,) tensor with
        one side per scene (fovea.py, "Zoom in training"). None means native. When fix (and a tensor side) is on the CPU, the
        valid tokens are counted there, with no read from the device. fix and side are then sent to the device without
        waiting for it."""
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
        size = None if self.fov.native(side) else g["size"]   # a zoomed glimpse: its box sides, for the size rotation
        m = self.model
        add = m.sz(size_feats(g["size"]).to(m.sz.weight.dtype)) if (m is not None and m.c.size_in_enc) else None   # the size term before DINOv3 (module docstring)
        if getattr(self.encoder, "pos_scene", False):      # pos_scene: the angles of each token come from its place in the scene
            half = self.fov.frame.scene / 2                # g["pos"] is (row, col) in [-1, 1] over the scene: x, y px from its centre
            ctr = torch.stack([g["pos"][..., 1], g["pos"][..., 0]], -1).float() * half + (half if self.encoder.pos_corner else 0.0)
            return with_glimpse_cls(self.encoder(tok, valid, add=add, size=g["size"], ctr=ctr, with_cls=self.cls), g, self.cls)
        return with_glimpse_cls(self.encoder(tok, valid, add=add, idx=idx, size=size, with_cls=self.cls), g, self.cls)
