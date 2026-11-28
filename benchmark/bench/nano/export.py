"""bench latency on the Jetson Nano, part 1, on this machine's CPU: a avit model's look and read as ONNX graphs (opset 13)
for TensorRT 8.2, the token counts its timed looks take, and the inputs and float32 reference outputs the Nano's engines are timed
and checked with.

The look is the model's own code as run() executes it for one look (its glimpser, or the benchmark's token cut when the model runs
through it, then its canvas update), traced with the number n of tokens kept as a dynamic size (the input "nsel", whose length is n),
so one graph gives every engine. The read is run()'s output step (the canvas read out, de-standardised, averaged to 32 x 32 for a
larger canvas, and the CLS for a model that predicts one). Some operations have no TensorRT 8.2 form, so the export replaces them
with the same values computed another way, each checked here:
  - scaled_dot_product_attention (no export below opset 14) -> softmax(q k^T * scale + mask) v.
  - apply_2d_rope (slice assignment into an empty tensor) and compute_2d_rope (tile, exported as If nodes) -> the same with cat.
  - the field's integral image: the window cut around the fixation reads the fixation's value in Python (int(fix)), and TensorRT
    runs CumSum as a loop over 1,281 rows; it is exported as a tiled scan in plain matrix products (exact in float32, all values
    integers below 2^24) under the module name "field", which the TensorRT graph replaces with the FieldIntegral plugin
    (device/field_plugin.cu, the package's int32 arithmetic).
  - the kept tokens' order (a stable argsort of the valid mask, cut to n) -> TopK over valid * (N - i), the same order.
  - tokens stay int32 where the package casts them to uint8 (the same values; TensorRT 8.2 has no uint8 tensors).
  - adaptive_avg_pool2d 45 -> 32 (a 720 px canvas read at 32 x 32; not exportable for sizes that do not divide) -> two matrix products.
  - grid_sample (a PE-Spatial backbone reads its absolute position table at the kept tokens' places; opset 16) -> four gathers.
  - integer Clip (TensorRT 8.2 clips floats only) -> Max and Min, in the graph.
  - PE's rope (pe.rope: each frequency's angle on an adjacent pair by repeat_interleave, which the exporter gives no known rank when
    the positions are a graph input, a token set's layout) -> the pair made by stack and flatten, the same angles.
usage: python -m bench.nano.export --record model.json --folder <model folder> --out <dir> [--passes P]"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .. import policies
from ..job import tokens as cut
from ..job.adapter import Adapter
from ..job.flops import COST_LOOKS, COST_SEQUENCES, cost_places, cost_policies

OPSET = 13
if not torch.cuda.is_available():      # the export runs on the CPU: a model that pins its looks for the copy to the device keeps them as they are
    torch.Tensor.pin_memory = lambda self, *args, **kwargs: self
FIELD_SCOPE = "/field/"          # the node-name scope of the integral image, replaced by the plugin in the TensorRT graph


# ------------------------------------------------------------------------------------------------------------------- replacements
SOFTMAX = {"exp": False}      # True: softmax written as exp and sums (export_graph's caller sets it)


def sdpa_math(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
    assert dropout_p == 0.0 and not is_causal and not enable_gqa
    s = scale if scale is not None else 1.0 / math.sqrt(q.shape[-1])
    a = torch.matmul(q, k.transpose(-2, -1)) * s
    if attn_mask is not None:
        a = a.masked_fill(~attn_mask, float("-inf")) if attn_mask.dtype == torch.bool else a + attn_mask
    if SOFTMAX["exp"]:
        e = torch.exp(a - a.amax(-1, keepdim=True))
        return torch.matmul(e / e.sum(-1, keepdim=True), v)
    return torch.matmul(torch.softmax(a, -1), v)


def rope_cat(x, rope):
    """apply_2d_rope with the unrotated prefix joined by cat."""
    n_prefix = int(x.shape[2]) - int(rope.sin.shape[2])
    half = x.shape[3] // 2
    rotated = x[:, :, n_prefix:].float()
    swapped = torch.cat([-rotated[..., half:], rotated[..., :half]], dim=-1)
    out = (rotated * rope.cos + swapped * rope.sin).to(x.dtype)
    return out if n_prefix == 0 else torch.cat([x[:, :, :n_prefix], out], 2)


def rope_tables_for(rope_module):
    def compute_2d_rope(*, positions, periods):
        angles = 2 * math.pi * positions.unsqueeze(-1) / periods
        angles = angles.flatten(-2, -1)
        angles = torch.cat([angles, angles], -1)
        return rope_module.RoPE(sin=torch.sin(angles).unsqueeze(1), cos=torch.cos(angles).unsqueeze(1))
    return compute_2d_rope


def pe_rope_stacked(xy, head_dim=64, theta=10000.0):
    """PE's rope (avit pe.rope) with each angle put on its adjacent pair by stack and flatten instead of repeat_interleave."""
    n = head_dim // 4
    inv = 1.0 / theta ** (torch.arange(0, 2 * n, 2, dtype=torch.float32, device=xy.device) / (2 * n))
    parts = []
    for a in (0, 1):
        v = xy[:, a, None].float() * inv
        parts.append(torch.stack([v, v], -1).flatten(-2))
    ang = torch.cat(parts, -1)
    return torch.cos(ang), torch.sin(ang)


def pool_matrix(size: int, out: int) -> torch.Tensor:
    """(out, size): row i averages [floor(i size / out), ceil((i + 1) size / out)), adaptive_avg_pool's windows."""
    m = torch.zeros(out, size)
    for i in range(out):
        s0, s1 = (i * size) // out, -((-(i + 1) * size) // out)
        m[i, s0:s1] = 1.0 / (s1 - s0)
    return m


def adaptive_pool_mm(x, output_size):
    """F.adaptive_avg_pool2d on (B, C, H, W) as two matrix products (the same windows)."""
    oh, ow = (output_size, output_size) if not isinstance(output_size, (tuple, list)) else output_size
    oh, ow = int(oh), int(ow)      # sizes made from the input's shape are traced values; the windows need plain integer arithmetic
    H, W = x.shape[-2:]
    y = torch.matmul(pool_matrix(int(H), oh), x)                 # (B, C, oh, W)
    return torch.matmul(y, pool_matrix(int(W), ow).t())          # (B, C, oh, ow)


def grid_sample_gathers(input, grid, mode="bilinear", padding_mode="zeros", align_corners=None):
    """F.grid_sample on (B, C, H, W) for bilinear sampling with zeros or border padding, in gathers and weights (grid_sample has no
    export below opset 16)."""
    assert mode == "bilinear" and padding_mode in ("zeros", "border"), f"grid_sample {mode}, {padding_mode}"
    B, C, H, W = input.shape
    x, y = grid[..., 0].float(), grid[..., 1].float()
    if align_corners:
        ix, iy = (x + 1) / 2 * (W - 1), (y + 1) / 2 * (H - 1)
    else:
        ix, iy = ((x + 1) * W - 1) / 2, ((y + 1) * H - 1) / 2
    if padding_mode == "border":
        ix = torch.minimum(torch.maximum(ix, torch.zeros_like(ix)), torch.full_like(ix, W - 1))
        iy = torch.minimum(torch.maximum(iy, torch.zeros_like(iy)), torch.full_like(iy, H - 1))
    x0, y0 = torch.floor(ix), torch.floor(iy)
    wx1, wy1 = ix - x0, iy - y0
    flat = input.reshape(B, C, H * W)
    out = 0
    for xc, wx in ((x0, 1 - wx1), (x0 + 1, wx1)):
        for yc, wy in ((y0, 1 - wy1), (y0 + 1, wy1)):
            inside = ((xc >= 0) & (xc <= W - 1) & (yc >= 0) & (yc <= H - 1)).to(input.dtype)
            xi = torch.minimum(torch.maximum(xc, torch.zeros_like(xc)), torch.full_like(xc, W - 1))
            yi = torch.minimum(torch.maximum(yc, torch.zeros_like(yc)), torch.full_like(yc, H - 1))
            idx = (yi * W + xi).long().reshape(B, -1)
            picked = torch.gather(flat, 2, idx[:, None, :].expand(B, C, idx.shape[1])).reshape(B, C, *grid.shape[1:3])
            out = out + picked * (wx * wy * inside)[:, None].to(input.dtype)
    return out


def stable_order(invalid: torch.Tensor) -> torch.Tensor:
    """argsort(invalid, stable=True) for a 0/1 mask along its last axis: the zeros in index order, then the ones."""
    L = invalid.shape[-1]
    key = (1.0 - invalid.float()) * float(2 * L) + torch.arange(L, 0, -1, dtype=torch.float32)
    return torch.topk(key, L, dim=-1).indices


def integral_tiled(win):
    """win (B, 3, 1281, 1281) float32 integers 0..255 (the field, a zero first row and column) -> (B, 3, 1281 * 1281) int32, its
    integral image (the package's cumsum(-1).cumsum(-2) in int32), by in-tile prefix sums in 21 x 21 tiles (float32 matrix products
    with a triangular matrix, exact: every value an integer below 2^24) and the tiles' offsets added in int32."""
    B = win.shape[0]
    b, nb = 21, 61
    T = torch.triu(torch.ones(b, b))
    Sx = torch.triu(torch.ones(nb, nb), diagonal=1)
    Lw = torch.matmul(win.reshape(B, 3, 1281, nb, b), T)
    L2 = torch.matmul(T.t(), Lw.reshape(B, 3, nb, b, 1281))
    L6 = L2.reshape(B, 3, nb, b, nb, b)
    A = torch.matmul(L6[..., b - 1], Sx)
    Bm = torch.matmul(Sx.t(), L2[:, :, :, b - 1, :])
    tt = L6[:, :, :, b - 1, :, b - 1]
    hi = torch.floor(tt / 1024.0)
    lo = tt - hi * 1024.0
    Cc = torch.matmul(torch.matmul(Sx.t(), hi), Sx).to(torch.int32) * 1024 + torch.matmul(torch.matmul(Sx.t(), lo), Sx).to(torch.int32)
    ii = (L6.to(torch.int32) + A.to(torch.int32)[..., None] + Bm.to(torch.int32).reshape(B, 3, nb, 1, nb, b) + Cc.reshape(B, 3, nb, 1, nb, 1))
    return ii.reshape(B, 3, 1281 * 1281)


def integral_tiled_any(win):
    """integral_tiled for any (B, C, H1, W1) window (zero-padded to whole 21 px tiles, then cut back): (B, C, H1 * W1) int32."""
    B, C, H1, W1 = win.shape
    b = 21
    nh, nw = -(-int(H1) // b), -(-int(W1) // b)
    x = F.pad(win, (0, nw * b - int(W1), 0, nh * b - int(H1)))
    T = torch.triu(torch.ones(b, b))
    Sw, Sh = torch.triu(torch.ones(nw, nw), diagonal=1), torch.triu(torch.ones(nh, nh), diagonal=1)
    Lw = torch.matmul(x.reshape(B, C, nh * b, nw, b), T)
    L2 = torch.matmul(T.t(), Lw.reshape(B, C, nh, b, nw * b))
    L6 = L2.reshape(B, C, nh, b, nw, b)
    A = torch.matmul(L6[..., b - 1], Sw)
    Bm = torch.matmul(Sh.t(), L2[:, :, :, b - 1, :])
    tt = L6[:, :, :, b - 1, :, b - 1]
    hi = torch.floor(tt / 1024.0)
    lo = tt - hi * 1024.0
    Cc = torch.matmul(torch.matmul(Sh.t(), hi), Sw).to(torch.int32) * 1024 + torch.matmul(torch.matmul(Sh.t(), lo), Sw).to(torch.int32)
    ii = (L6.to(torch.int32) + A.to(torch.int32)[..., None] + Bm.to(torch.int32).reshape(B, C, nh, 1, nw, b) + Cc.reshape(B, C, nh, 1, nw, 1))
    return ii.reshape(B, C, nh * b, nw * b)[:, :, :int(H1), :int(W1)].reshape(B, C, int(H1) * int(W1))


class Window(torch.nn.Module):
    """The integral image of a fixed window [x0, x0 + width) x [y0, y0 + height) of an image (1, 3, H, W) (zeros outside it), with a
    zero first row and column, as tokensets.box_tokens makes it for a look of token sets; the TensorRT graph replaces it with the
    WindowIntegral plugin, the window as its attributes (kept in attrs)."""

    def __init__(self):
        super().__init__()
        self.attrs = None

    def forward(self, img, x0: int, y0: int, width: int, height: int):
        self.attrs = {"x0": int(x0), "y0": int(y0), "width": int(width), "height": int(height)}
        H, W = int(img.shape[-2]), int(img.shape[-1])
        sp = F.pad(img.float(), (0, 1, 0, 1))

        def axis(origin, n, S):
            j = torch.arange(n + 1)
            p = origin - 1 + j
            return torch.where((j >= 1) & (p >= 0) & (p < S), p, torch.full_like(p, S))
        return integral_tiled_any(sp[:, :, axis(y0, height, H)][:, :, :, axis(x0, width, W)])


class Field(torch.nn.Module):
    """The field's integral image for one look (batch 1): the FIELD px window about the fixation of the scene zero-padded by HALF,
    with a zero first row and column, by gathers from the scene padded with one zero row and column."""

    def __init__(self, field: int, half: int):
        super().__init__()
        assert field == 1280, "the tiled scan and the plugin are for a 1,280 px field"
        self.field_px, self.half = field, half

    def forward(self, scene, fix):
        H, W = int(scene.shape[-2]), int(scene.shape[-1])
        sp = F.pad(scene.float(), (0, 1, 0, 1))
        j = torch.arange(self.field_px + 1)

        def axis(c, S):
            p = c - self.half - 1 + j
            return torch.where((j >= 1) & (p >= 0) & (p < S), p, torch.full_like(p, S))
        rows, cols = axis(fix[0, 1], H), axis(fix[0, 0], W)
        return integral_tiled(sp[:, :, rows][:, :, :, cols])


# ---------------------------------------------------------------------------------------------------------------- the model's parts
def frozen(obj, seen=None, depth=0) -> None:
    """requires_grad off for every torch.nn.Module reachable from obj, so the tracer can keep the weights as constants."""
    seen = set() if seen is None else seen
    if id(obj) in seen or depth > 4 or obj is None or isinstance(obj, (str, bytes, int, float, bool, torch.Tensor)):
        return
    seen.add(id(obj))
    if isinstance(obj, torch.nn.Module):
        obj.requires_grad_(False)
        return
    values = obj.values() if isinstance(obj, dict) else obj if isinstance(obj, (list, tuple)) else getattr(obj, "__dict__", {}).values()
    for value in values:
        frozen(value, seen, depth + 1)


def package_model(adapter: Adapter):
    """The avit Model the adapter runs (with its glimpser, canvas model m, std, frame and passes)."""
    if isinstance(adapter.model, cut.TokenCut):
        return adapter.model.glimpser.model
    found = cut.avit_model(adapter.model) or canvas_model(adapter.model)
    if found is None:
        raise SystemExit("bench latency on the Nano exports avit models (a glimpser over a Fovea, a canvas model m); this one is not")
    return found


def canvas_model(obj, seen=None, depth=0):
    """A avit Model held by obj (itself, an attribute, or theirs) by its parts alone: a glimpser over a Fovea (idx, valid) with an
    encoder, and a canvas model m. tokens.avit_model also asks for RoPE tables, which a backbone with absolute positions
    (DINOv2) has not; the export needs none."""
    seen = set() if seen is None else seen
    if id(obj) in seen or depth > 3 or obj is None or isinstance(obj, (str, bytes, int, float, bool, torch.Tensor)):
        return None
    seen.add(id(obj))
    glimpser = getattr(obj, "glimpser", None)
    fov = getattr(glimpser, "fov", None)
    if fov is not None and hasattr(fov, "idx") and hasattr(fov, "valid") and getattr(glimpser, "encoder", None) is not None and hasattr(obj, "m"):
        return obj
    for value in getattr(obj, "__dict__", {}).values():
        found = canvas_model(value, seen, depth + 1)
        if found is not None:
            return found
    return None


def own_valid(adapter: Adapter, model):
    """The entry's own valid-token looks (valid_tokens.ValidLooks: look(scenes, fix, n) and field()), kept on the package Model or on
    the entry; None for an entry that runs the package's glimpser (or the benchmark's cut)."""
    for holder in (model, getattr(adapter.model, "inner", adapter.model)):
        own = getattr(holder, "valid", None)
        if own is not None and hasattr(own, "look") and hasattr(own, "field"):
            return own
    return None


class Counter:
    """The number of tokens inside the scene of each look, counted on the CPU as the token cut counts them (tokens.ValidGlimpser)."""

    def __init__(self, model, adapter):
        self.valid_glimpser = cut.ValidGlimpser(model)
        if hasattr(self.valid_glimpser.host, "set_scene"):
            width, height = adapter.reference_size()
            self.valid_glimpser.host.set_scene(width, height)

    def __call__(self, places: torch.Tensor) -> list[int]:
        return self.valid_glimpser.count(places.long())


class Look(torch.nn.Module):
    """One look: (scene int32 (1, 3, H, W), fix int32 (1, 2), nsel (n,), canvas) -> the next canvas. The model's own glimpser (or the
    benchmark's cut) and canvas update, with the replacements of the module docstring installed by patched()."""

    def __init__(self, model, fovea_module, own=None):
        super().__init__()
        self.model, self.own = model, own
        self.field = Field(fovea_module.FIELD, fovea_module.HALF)
        self.nsel = None

    def forward(self, scene, fix, nsel, canvas):
        self.nsel = nsel
        if self.own is not None:      # an entry that keeps the valid tokens itself (valid_tokens.ValidLooks), as its run() calls it
            f, g = self.own.look(scene, fix.long(), nsel.shape[0])
        else:
            f, g = self.model.glimpser(scene, fix.long())
        C, _ = self.model.m.glimpse(canvas, f, g, self.model.passes)
        return C

    def glimpse(self, scene, fix, nsel):
        self.nsel = nsel
        if self.own is not None:
            return self.own.look(scene, fix.long(), nsel.shape[0])
        return self.model.glimpser(scene, fix.long())


class Encode(torch.nn.Module):
    """The look's first part: (scene, fix, nsel) -> the kept tokens' features and their geometry's tensors (Look.glimpse), bool and
    int64 tensors as int32 (TensorRT 8.2 passes neither between engines). keys: the geometry's tensor entries, in order."""

    def __init__(self, look: Look, keys: list[str]):
        super().__init__()
        self.look, self.keys = look, keys

    def forward(self, scene, fix, nsel):
        f, g = self.look.glimpse(scene, fix, nsel)
        return (f.float(), *[g[k].to(torch.int32) if g[k].dtype in (torch.bool, torch.int64) else g[k] for k in self.keys])


class Update(torch.nn.Module):
    """The look's second part: (canvas, features, geometry tensors) -> the next canvas (the model's canvas update at its passes)."""

    def __init__(self, look: Look, keys: list[str], dtypes: dict, constant: dict):
        super().__init__()
        self.look, self.keys, self.dtypes, self.constant = look, keys, dtypes, constant

    def forward(self, canvas, features, *geometry):
        g = dict(self.constant)
        for k, v in zip(self.keys, geometry):
            g[k] = v.to(self.dtypes[k])
        C, _ = self.look.model.m.glimpse(canvas, features, g, self.look.model.passes)
        return C


class Read(torch.nn.Module):
    """run()'s output step after a look, as the entry computes it: run() over one look whose glimpse and canvas update are replaced by
    the identity, so what is traced is exactly the entry's read (the canvas read out and de-standardised, averaged to 32 x 32 for a
    larger square canvas, the CLS for a model that predicts one). canvas -> features (1, rows, cols, D) [, cls (1, D)]."""

    def __init__(self, adapter: Adapter, model, scene_u8, fix):
        super().__init__()
        self.adapter, self.model, self.scene, self.fix = adapter, model, scene_u8, fix

    def forward(self, canvas):
        model = self.model
        glimpser, glimpse = model.glimpser, model.m.glimpse
        class Identity:      # the glimpse replaced, the glimpser's attributes (its Fovea, ...) kept for the run()'s own use
            def __call__(self, *args, **kwargs):
                return None, None

            def __getattr__(self, name):
                return getattr(glimpser, name)
        model.glimpser = Identity()
        own = getattr(self.adapter.model, "valid", None) or getattr(getattr(self.adapter.model, "inner", None), "valid", None)
        own_look = None
        if own is not None and hasattr(own, "look"):
            own_look = own.look
            own.look = lambda *args, **kwargs: (None, None)
        model.m.glimpse = lambda C, f, g, passes: (C, None)
        holder = getattr(self.adapter.model, "glimpser", None)      # the token cut's glimpser: its run() sets the counts, which the look's
        counts = getattr(holder, "counts", None)                    # export reads from the traced nsel (patched), so they are put back
        try:
            o = self.adapter.model.run(self.scene, self.fix, [1], state=canvas, return_canvas=False)
        finally:
            if counts is not None:
                holder.counts = counts
            model.glimpser = glimpser
            del model.m.glimpse
            if own_look is not None:
                del own.look
        features = o["features"][:, 0].float()
        return (features, o["cls"][:, 0].float()) if o.get("cls") is not None else features


@contextlib.contextmanager
def patched(model, look: Look):
    """The replacements of the module docstring, installed on the loaded model's modules for the export, removed after."""
    undo = []

    def put(obj, name, value):
        undo.append((obj, name, name in vars(obj), vars(obj).get(name)))
        setattr(obj, name, value)

    put(F, "scaled_dot_product_attention", sdpa_math)
    put(F, "adaptive_avg_pool2d", adaptive_pool_mm)
    put(F, "grid_sample", grid_sample_gathers)
    package = type(model.glimpser.fov).__module__.rsplit(".", 1)[0]
    pe_module = sys.modules.get(f"{package}.pe")
    if pe_module is not None and callable(getattr(pe_module, "rope", None)):
        put(pe_module, "rope", pe_rope_stacked)
    rope_module = sys.modules.get(f"{package}.rope")
    apply_rope, compute_rope = (rope_module.apply_2d_rope, rope_module.compute_2d_rope) if rope_module is not None else (None, None)
    for name, module in list(sys.modules.items()):
        if module is None or not (name == package or name.startswith(package + ".")):
            continue
        if apply_rope is not None and getattr(module, "apply_2d_rope", None) is apply_rope:
            put(module, "apply_2d_rope", rope_cat)
        if compute_rope is not None and getattr(module, "compute_2d_rope", None) is compute_rope:
            put(module, "compute_2d_rope", rope_tables_for(rope_module))
        if getattr(module, "scaled_dot_product_attention", None) is not None:
            put(module, "scaled_dot_product_attention", sdpa_math)
    glimpser = model.glimpser
    fov = glimpser.fov
    fovea = sys.modules[type(fov).__module__]
    own = look.own
    if own is not None:      # the entry's own valid-token looks: its field and kept order
        put(own, "field", lambda scenes, fix: look.field(scenes, fix))

        def argsort(x, dim=-1, descending=False, stable=False):
            assert stable and not descending and x.dtype in (torch.uint8, torch.int8, torch.bool), "a stable sort of a mask"
            return stable_order(x)
        put(torch, "argsort", argsort)
    elif isinstance(glimpser, cut.ValidGlimpser):        # the benchmark's cut: its count, kept order and field
        class Count(list):
            def pop(self, index=-1):
                return look.nsel.shape[0]

            def __bool__(self):
                return True
        put(glimpser, "counts", Count())
        put(glimpser, "field", lambda scenes, fix: look.field(scenes, fix))
        def argsort(x, dim=-1, descending=False, stable=False):
            assert stable and not descending and x.dtype in (torch.uint8, torch.int8, torch.bool), "the cut's stable sort of a mask"
            return stable_order(x)
        put(torch, "argsort", argsort)
    else:                                              # the package's glimpser: its tokens and its drop of the tokens outside
        def tokens(scenes, fix, side=None):
            assert side is None or fov.native(side), "a zoomed glimpse is not a benchmark look"
            B = scenes.shape[0]
            ii = look.field(scenes, fix)
            a, b_, c, d = (ii[:, :, i] for i in fov.idx)
            t = (a - b_ - c + d).view(B, 3, fov.N, fovea.TOKEN, fovea.TOKEN).floor_divide(fov.div)
            return t.permute(0, 2, 1, 3, 4).contiguous(), fov.valid(fix)
        put(fov, "tokens", tokens)
        encoder = sys.modules[type(glimpser).__module__]
        if hasattr(encoder, "drop_outside"):
            def drop_outside(tok, g, M=None):      # M (a count the caller made on the host) gives way to the traced nsel
                valid = g["valid"]
                B, N = valid.shape
                M = look.nsel.shape[0]
                idx = stable_order((~valid).to(torch.uint8))[:, :M]
                take = lambda v: torch.gather(v, 1, idx.view(B, M, *([1] * (v.dim() - 2))).expand(B, M, *v.shape[2:]))
                g2 = {k: (take(v) if torch.is_tensor(v) and v.dim() >= 2 and v.shape[:2] == (B, N) else v) for k, v in g.items()}
                return take(tok), g2, idx
            put(encoder, "drop_outside", drop_outside)
        elif not getattr(glimpser, "drop", True) is False:
            raise SystemExit("the model's glimpser drops tokens in a way this export does not know")
    try:
        yield
    finally:
        for obj, name, own, value in reversed(undo):
            if own:
                setattr(obj, name, value)
            else:
                delattr(obj, name)


# ------------------------------------------------------------------------------------------------------------------------- export
def export_graph(module, inputs, in_names, out_names, path: Path, dynamic=None) -> list[str]:
    import onnx
    import onnxslim

    raw = path.with_suffix(".raw.onnx")
    torch.onnx.export(module, tuple(inputs), str(raw), input_names=in_names, output_names=out_names, opset_version=OPSET, dynamo=False,
                      do_constant_folding=True, dynamic_axes=dynamic)
    slim = onnxslim.slim(onnx.load(str(raw)))
    onnx.save(slim, str(path))
    if not loads(path):          # onnxslim can leave a node with no inputs (a tiling's empty pieces): the graph as exported then
        print(f"{path.name}: onnxslim's graph does not load; the exported graph is kept unslimmed", flush=True)
        raw.replace(path)
        return sorted({n.op_type for n in onnx.load(str(path), load_external_data=False).graph.node})
    raw.unlink()
    return sorted({n.op_type for n in slim.graph.node})


def loads(path: Path) -> bool:
    import onnxruntime as ort

    try:
        ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        return True
    except Exception:      # noqa: BLE001 - any failure to load
        return False


def graph_inputs(path: Path) -> set[str]:
    import onnx

    return {i.name for i in onnx.load(str(path), load_external_data=False).graph.input}


def stats(got, ref) -> dict:
    a, b = np.asarray(got, np.float64), np.asarray(ref, np.float64)
    a2, b2 = a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1])
    cos = (a2 * b2).sum(-1) / (np.linalg.norm(a2, axis=-1) * np.linalg.norm(b2, axis=-1) + 1e-30)
    return {"rel_rms": float(np.sqrt(((a - b) ** 2).mean() / max((b ** 2).mean(), 1e-30))), "cos_min": float(cos.min()), "max_abs": float(np.abs(a - b).max())}


def save_case(folder: Path, case: str, inputs: dict, outputs: dict) -> None:
    """Raw inputs and float32 reference outputs of one case; <case>.json names their shapes and dtypes (device/time_engine.py)."""
    rec = {"inputs": {}, "outputs": {}}
    for name, t in inputs.items():
        a = t.detach().cpu().numpy()
        a.tofile(folder / f"{case}.in.{name}.bin")
        rec["inputs"][name] = [list(a.shape), str(a.dtype)]
    for name, t in outputs.items():
        a = t.detach().cpu().numpy().astype(np.float32)
        a.tofile(folder / f"{case}.out.{name}.bin")
        rec["outputs"][name] = [list(a.shape), str(a.dtype)]
    (folder / f"{case}.json").write_text(json.dumps(rec, indent=1))


def ort_outputs(path: Path, feeds: dict) -> list[np.ndarray]:
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return session.run(None, {k: v.detach().cpu().numpy() for k, v in feeds.items()})


def plugin_graph(src: Path, dst: Path) -> int:
    """The look graph for TensorRT: the field subgraph (scope FIELD_SCOPE) replaced by one FieldIntegral node fed by the graph inputs
    scene and fix, and integer Clip nodes by Max and Min. Returns the number of field nodes replaced."""
    import onnx
    from onnx import helper, numpy_helper

    m = onnx.load(str(src))
    g = m.graph
    field = [n for n in g.node if FIELD_SCOPE in n.name]
    if not field:
        m = bool_through_int32(uint8_to_int32(clip_to_max_min(full_scatter_to_identity(m))))
        onnx.save(m, str(dst))
        return 0
    made = {o for n in field for o in n.output}
    used_outside = {i for n in g.node if FIELD_SCOPE not in n.name for i in n.input} | {o.name for o in g.output}
    outs = sorted(made & used_outside)
    assert len(outs) == 1, f"the field subgraph has {len(outs)} outputs used outside it"
    keep = [n for n in g.node if FIELD_SCOPE not in n.name]
    node = helper.make_node("FieldIntegral", ["scene", "fix"], [outs[0]], name="FieldIntegral", domain="trt")
    keep.insert(min(i for i, n in enumerate(keep) if outs[0] in n.input), node)
    m.graph.ClearField("node")
    m.graph.node.extend(keep)
    if not any(o.domain == "trt" for o in m.opset_import):
        m.opset_import.append(helper.make_opsetid("trt", 1))
    m = clip_to_max_min(full_scatter_to_identity(m))
    m = uint8_to_int32(m)
    m = bool_through_int32(m)
    need = {o.name for o in m.graph.output}
    alive = []
    for n in reversed(list(m.graph.node)):
        if any(o in need for o in n.output):
            alive.append(n)
            need |= {i for i in n.input if i}
    alive.reverse()
    m.graph.ClearField("node")
    m.graph.node.extend(alive)
    inits = [t for t in m.graph.initializer if t.name in need]
    m.graph.ClearField("initializer")
    m.graph.initializer.extend(inits)
    onnx.save(m, str(dst))
    return len(field)


def uint8_to_int32(m):
    """Casts to uint8 (tokens 0..255 and masks) as casts to int32: the same values, and TensorRT 8.2 has no uint8 tensors."""
    import onnx

    for n in m.graph.node:
        if n.op_type == "Cast":
            for a in n.attribute:
                if a.name == "to" and a.i == onnx.TensorProto.UINT8:
                    a.i = onnx.TensorProto.INT32
    from onnx import numpy_helper

    for t in m.graph.initializer:
        if t.data_type == onnx.TensorProto.UINT8:
            t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(t).astype(np.int32), t.name))
    for n in m.graph.node:      # constants held by Constant nodes
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value" and a.t.data_type == onnx.TensorProto.UINT8:
                    a.t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(a.t).astype(np.int32), a.t.name))
    return m


BOOL_DATA_INPUTS = {"Gather": [0], "GatherElements": [0], "GatherND": [0], "Concat": None, "Expand": [0], "Tile": [0], "Slice": [0]}


def bool_through_int32(m):
    """Boolean data through the ops TensorRT 8.2 takes no BOOL in (BOOL_DATA_INPUTS: gathers, concat, ...): cast to int32 before and
    back to bool after, the same values."""
    import onnx
    from onnx import helper

    inferred = onnx.shape_inference.infer_shapes(m)
    types = {v.name: v.type.tensor_type.elem_type for v in list(inferred.graph.value_info) + list(inferred.graph.input) + list(inferred.graph.output)}
    types.update({t.name: t.data_type for t in m.graph.initializer})
    B, I = onnx.TensorProto.BOOL, onnx.TensorProto.INT32
    nodes, k = [], 0
    for n in m.graph.node:
        slots = BOOL_DATA_INPUTS.get(n.op_type, [])
        slots = range(len(n.input)) if slots is None else slots
        cast = [i for i in slots if i < len(n.input) and n.input[i] and types.get(n.input[i]) == B]
        if not cast:
            nodes.append(n)
            continue
        for i in cast:
            k += 1
            name = f"{n.input[i]}_as_int32_{k}"
            nodes.append(helper.make_node("Cast", [n.input[i]], [name], to=I, name=f"bool_to_int32_{k}"))
            n.input[i] = name
        outs = list(n.output)
        for j, o in enumerate(outs):
            n.output[j] = f"{o}_int32"
        nodes.append(n)
        for o in outs:
            k += 1
            nodes.append(helper.make_node("Cast", [f"{o}_int32"], [o], to=B, name=f"int32_to_bool_{k}"))
    m.graph.ClearField("node")
    m.graph.node.extend(nodes)
    return m


WINDOW_SCOPE = "/window/"


def window_graph(src: Path, dst: Path, attrs: dict) -> int:
    """A token-set look graph for TensorRT: the window subgraph (scope WINDOW_SCOPE) replaced by one WindowIntegral node with the
    window as its attributes, fed by the subgraph's one input that is not a constant, then the other passes of plugin_graph."""
    import onnx
    from onnx import helper

    m = onnx.load(str(src))
    g = m.graph
    window = [n for n in g.node if WINDOW_SCOPE in n.name]
    made = {o for n in window for o in n.output}
    outs = sorted(made & ({i for n in g.node if WINDOW_SCOPE not in n.name for i in n.input} | {o.name for o in g.output}))
    assert len(outs) == 1, f"the window subgraph has {len(outs)} outputs used outside it"
    constants = {t.name for t in g.initializer} | {o for n in g.node if n.op_type == "Constant" for o in n.output}
    ins = sorted({i for n in window for i in n.input if i and i not in made and i not in constants})
    assert len(ins) == 1, f"the window subgraph reads {ins}"
    keep = [n for n in g.node if WINDOW_SCOPE not in n.name]
    node = helper.make_node("WindowIntegral", ins, [outs[0]], name="WindowIntegral", domain="trt", **attrs)
    keep.insert(min(i for i, n in enumerate(keep) if outs[0] in n.input), node)
    g.ClearField("node")
    g.node.extend(keep)
    if not any(o.domain == "trt" for o in m.opset_import):
        m.opset_import.append(helper.make_opsetid("trt", 1))
    m = bool_through_int32(uint8_to_int32(clip_to_max_min(full_scatter_to_identity(m))))
    need = {o.name for o in m.graph.output}
    alive = []
    for n in reversed(list(m.graph.node)):
        if any(o in need for o in n.output):
            alive.append(n)
            need |= {i for i in n.input if i}
    alive.reverse()
    m.graph.ClearField("node")
    m.graph.node.extend(alive)
    inits = [t for t in m.graph.initializer if t.name in need]
    m.graph.ClearField("initializer")
    m.graph.initializer.extend(inits)
    onnx.save(m, str(dst))
    return len(window)


def full_scatter_to_identity(m):
    """ScatterND into a constant tensor at constant indices that cover every place exactly once (tokensets.tokens writing a look's
    tokens into its zeros at batch 1) as the written values themselves: the same tensor, and TensorRT 8.2's Myelin compiler stops on
    the scatter plugin fed by a constant."""
    import itertools

    from onnx import helper, numpy_helper

    inits = {t.name: t for t in m.graph.initializer}
    nodes = []
    for n in m.graph.node:
        if n.op_type == "ScatterND" and n.input[0] in inits and n.input[1] in inits:
            data, indices = inits[n.input[0]], numpy_helper.to_array(inits[n.input[1]])
            k = indices.shape[-1]
            places = {tuple(int(v) for v in row) for row in indices.reshape(-1, k)}
            every = set(itertools.product(*[range(d) for d in list(data.dims)[:k]]))
            if places == every and indices.reshape(-1, k).shape[0] == len(every) and tuple(indices.shape[:-1]) == tuple(data.dims[:k]):
                nodes.append(helper.make_node("Identity", [n.input[2]], [n.output[0]], name=n.name + "_whole"))
                continue
        nodes.append(n)
    m.graph.ClearField("node")
    m.graph.node.extend(nodes)
    return m


def clip_to_max_min(m):
    """Integer Clip nodes (TensorRT 8.2 clips floats only) as Max and Min with the same bounds."""
    import onnx
    from onnx import helper

    inferred = onnx.shape_inference.infer_shapes(m)
    types = {v.name: v.type.tensor_type.elem_type for v in list(inferred.graph.value_info) + list(inferred.graph.input) + list(inferred.graph.output)}
    types.update({t.name: t.data_type for t in m.graph.initializer})
    ints = {onnx.TensorProto.INT32, onnx.TensorProto.INT64}
    nodes = []
    for n in m.graph.node:
        if n.op_type == "Clip" and types.get(n.input[0]) in ints:
            x = n.input[0]
            lo = n.input[1] if len(n.input) > 1 and n.input[1] else None
            hi = n.input[2] if len(n.input) > 2 and n.input[2] else None
            if lo:
                nodes.append(helper.make_node("Max", [x, lo], [n.output[0] + "_lo" if hi else n.output[0]], name=n.name + "_max"))
                x = n.output[0] + "_lo" if hi else n.output[0]
            if hi:
                nodes.append(helper.make_node("Min", [x, hi], [n.output[0]], name=n.name + "_min"))
            if not lo and not hi:
                nodes.append(helper.make_node("Identity", [x], [n.output[0]], name=n.name))
        else:
            nodes.append(n)
    m.graph.ClearField("node")
    m.graph.node.extend(nodes)
    return m


def single_most_tokens(count: Counter, width: int, height: int) -> dict:
    """The most tokens a single-fixation look keeps inside a width x height scene over every fixation place, and one place with it."""
    host = count.valid_glimpser.host
    best, where = -1, None
    for y0 in range(0, height, 64):
        ys, xs = torch.meshgrid(torch.arange(y0, min(y0 + 64, height)), torch.arange(width), indexing="ij")
        grid = torch.stack([xs.flatten(), ys.flatten()], -1).long()
        n = host.valid(grid).sum(1)
        i = int(n.argmax())
        if int(n[i]) > best:
            best, where = int(n[i]), [int(v) for v in grid[i].tolist()]
    return {"tokens": best, "fixation": where}


def look_counts(adapter: Adapter, count: Counter) -> dict:
    """Per look policy, the token counts of the COST_LOOKS looks of each of its COST_SEQUENCES fixed sequences (flops.cost_places), and
    one real fixation for every count met (the first look found with it)."""
    found, where = {}, {}
    for policy in cost_policies():
        rows = []
        for i in range(COST_SEQUENCES):
            places = cost_places(adapter, policy, i)
            ns = count(places)
            rows.append(ns)
            for k, n in enumerate(ns):
                where.setdefault(n, [int(v) for v in places[0, k].tolist()])
        found[policy] = rows
    return {"policies": found, "fixations": {str(n): where[n] for n in sorted(where)}}


def token_angles_for(backbone_type):
    """The backbone's token_angles (avit encoder: RoPE angles of a token set's tokens) with its slice assignment of the size
    rotation's angles into the picked pairs (a32[..., tok_pick] = ...) written as a where over a constant mask, and tile as cat: the
    same angles, as the exporter writes the assignment with empty index tensors for some layouts (an invalid graph)."""
    import math as _math

    original = backbone_type.token_angles

    def token_angles(self, ctr, side):
        if self.tok_layout is None or self.tok_layout == "add":
            pos = torch.stack([ctr[..., 1], ctr[..., 0]], -1).float() / self.half
            a = (2 * _math.pi * pos[..., None] * self.inv).flatten(-2, -1)
            ang = torch.cat([a, a], -1)
            if self.tok_layout == "add":
                l = torch.log2(side.float() / 16.0)
                nf = self.tok_per.shape[0]
                b = (2 * _math.pi * l[..., None, None] / self.tok_per).expand(*l.shape, 2, nf).flatten(-2, -1)
                ang = ang + torch.cat([b, b], -1)
            return ang
        pos = torch.stack([ctr[..., 1], ctr[..., 0]], -1).float() / self.half
        a = (2 * _math.pi * pos[..., None] * self.inv).flatten(-2, -1)
        half = self.hd // 2
        a32 = a[..., :half]
        mask = torch.zeros(half, dtype=torch.bool)
        mask[self.tok_pick] = True
        per = torch.ones(half)
        per[self.tok_pick] = torch.as_tensor(self.tok_per10, dtype=torch.float32).flatten()
        l = torch.log2(side.float() / 16.0)
        a32 = torch.where(mask, 2 * _math.pi * l[..., None] / per, a32)
        return torch.cat([a32, a32], -1)
    return original, token_angles


class BoxesEncode(torch.nn.Module):
    """A look of token sets (policies.MULTI: several fixations as one token set), its first part, for any layout: (scene int32
    (1, 3, S, S), boxes int32 (N, 3) each token's box x0, y0, side in scene px, first int32 (1, 2) the look's first fixation, valid
    int32 (N,) 1 for the look's own tokens) -> the tokens' features (1, N, D), as the package's TokenSetGlimpser computes them at zoom
    1 (tokensets.tokens and box_tokens, then its encoder with the size term and key mask). The layout is an input and the size N is
    fixed (the most tokens a look of its case and number of fixations can hold; a shorter look padded as tokensets.tokens pads a batch:
    its first box repeated, masked, its tokens zero), so one engine serves every layout of a strategy and number of fixations, as a
    deployed model runs: a look's layout changes with every frame, while an engine is built once, ahead of time. Each box's
    16 x 16 token is cut from the integral image of the whole scene (the WindowIntegral plugin on the Nano) at its corners clamped to
    the scene: the same sums as the package's integral image of the boxes' window with zeros outside the scene."""

    def __init__(self, model, side: int):
        super().__init__()
        self.model, self.side = model, side
        self.window = Window()
        self.size_feats = sys.modules[type(model.token_glimpser).__module__].size_feats

    def forward(self, scene, boxes, first, valid):
        S = self.side
        ii = self.window(scene, 0, 0, S, S)[0]                     # (3, (S + 1)^2) int32, a zero first row and column
        b = boxes.long()
        x0, y0, s = b[:, 0], b[:, 1], b[:, 2]
        st = s // 16
        ar = torch.arange(17)
        xs = torch.clamp(x0[:, None] + st[:, None] * ar[None], 0, S)          # (n, 17) the token's pixel edges, clamped to the scene
        ys = torch.clamp(y0[:, None] + st[:, None] * ar[None], 0, S)
        W1 = S + 1
        idx = lambda r, c: (r[:, :, None] * W1 + c[:, None, :]).flatten()
        a, b_, c, d = (ii[:, idx(r, cc)] for r, cc in ((ys[:, 1:], xs[:, 1:]), (ys[:, 1:], xs[:, :-1]), (ys[:, :-1], xs[:, 1:]), (ys[:, :-1], xs[:, :-1])))
        keep = valid > 0                                            # (N,) the look's own tokens; the rest pad the engine's fixed size
        tok = (a - b_ - c + d).view(3, -1, 16, 16).floor_divide((st * st).to(torch.int32).view(1, -1, 1, 1))
        tok = (tok * keep.to(torch.int32).view(1, -1, 1, 1)).to(torch.uint8).permute(1, 0, 2, 3)[None]   # padding tokens zero, as the package's
        size = s.float()[None]
        rel = torch.stack([x0 + s // 2 - first[0, 0].long(), y0 + s // 2 - first[0, 1].long()], -1).float()[None]
        valid = keep[None]
        glimpser = self.model.token_glimpser
        m = glimpser.model
        add = m.sz(self.size_feats(size).to(m.sz.weight.dtype)) if (m is not None and m.c.size_in_enc) else None
        return glimpser.encoder(tok, valid, add=add, size=size, ctr=rel).float()


# The most tokens a look of F fixations can hold on a 512 px scene, per token-set case at zoom 1: the size of its engines on the Nano.
# separate: each fixation's pattern keeps at most 93 tokens inside the scene (the most over every fixation place), so 93 F. tile64
# (tokensets.tiling): at most 64 tokens of 64 px when every 128 px cell is split, and each fixation splits at most 3 x 3 cells of 64 px
# into 32 px (27 more) and 3 x 3 of those into 16 px (27 more), so 64 + 54 F; every single fixation place and a search over sets of
# 2 and 4 fixations reach exactly these.
ENGINE_TOKENS_SCENE = (512,)
ENGINE_TOKENS = {"separate": {1: 93, 2: 186, 4: 372}, "tile64": {1: 118, 2: 172, 4: 280}}


def padded(boxes: torch.Tensor, first: torch.Tensor, g: dict, keys: list[str], N: int):
    """A look of n tokens padded to N as tokensets.tokens pads a batch's shorter look: its first box repeated, masked (valid 0); its
    geometry tensors likewise. Returns boxes (N, 3), valid (N,) int32 and the geometry (1, N, ...)."""
    n = int(boxes.shape[0])
    assert n <= N, f"a look of {n} tokens past its engine's {N}"
    rep = lambda t, axis: torch.cat([t, t.narrow(axis, 0, 1).expand(*[N - n if i == axis else -1 for i in range(t.dim())])], axis) if N > n else t
    valid = torch.zeros(N, dtype=torch.int32)
    valid[:n] = 1
    geo = {}
    for k in keys:
        v = g[k]
        if k == "valid":
            geo[k] = valid[None].to(v.dtype)
        else:
            geo[k] = rep(v, 1)
    return rep(boxes, 0), valid, geo


def export_multi(adapter: Adapter, model, scene_u8, canvas0, out: Path, wanted: list[str]) -> dict | None:
    """The token-set policies' looks on the Nano, as flops.multi_costs counts them: for each policy, COST_SEQUENCES layouts of real
    frames for each fixation count F of 1, 2 and MAX_FIXATIONS, each a look of F fixations as one token set. Two graphs serve every
    policy and layout: the encode (BoxesEncode, the layout an input) and the canvas update (the layout's geometry as inputs, made on
    the host from the boxes as the package makes it). The Nano builds one engine of each at a fixed size for each case and F,
    ENGINE_TOKENS (the most tokens a look of that case and number of fixations can hold on the scene: compiled code differs only by
    model, strategy and fixations a look), each look padded to it and its padding masked, and times every layout on them. Every look's
    case keeps the package's own outputs on the unpadded layout (its TokenSetGlimpser's features, and run()'s next canvas)."""
    from ..job.flops import multi_cost_places, takes_token_sets, tracker_data

    if not wanted or tracker_data() is None or not takes_token_sets(adapter):
        return None
    H, W = int(scene_u8.shape[-2]), int(scene_u8.shape[-1])
    assert H == W and W in ENGINE_TOKENS_SCENE, f"token-set engine sizes are known for a {ENGINE_TOKENS_SCENE} px square scene"
    encoder = sys.modules[type(model.glimpser).__module__] if not isinstance(model.glimpser, cut.ValidGlimpser) else sys.modules[type(model.glimpser.original).__module__]
    if getattr(model, "token_glimpser", None) is None:
        model.token_glimpser = encoder.TokenSetGlimpser(model.enc if hasattr(model, "enc") else model.glimpser.encoder, model=model.m)
    scene_i32 = scene_u8.to(torch.int32)
    cases = out / "cases"
    cases.mkdir(exist_ok=True)
    looks, refs = {}, {}
    for policy in wanted:          # the package's own outputs on each layout, nothing patched
        tag = "" if policy == "Obj-MF-Overlap" else "_" + policy.lower().replace("-", "_")
        case = policies.multi_case(policy)
        looks[policy] = []
        for f in sorted({1, 2, policies.MAX_FIXATIONS}):
            N = ENGINE_TOKENS[case][f]
            for i in range(COST_SEQUENCES):
                places = multi_cost_places(adapter, f, i, policy)          # (1, 1, F, 2), on the policy's own layouts
                run_out = adapter.model.run(scene_u8, places, [1], state=canvas0.clone(), return_canvas=False, case=case)
                layouts = model.layouts(places, case)[0]
                feats, g = model.token_glimpser(scene_u8, None, layouts=layouts)
                name = f"multi{tag}_f{f}_i{i}"
                boxes = torch.from_numpy(np.asarray(layouts[0].boxes)).to(torch.int32)
                first = torch.from_numpy(np.asarray(layouts[0].fr[:1])).to(torch.int32)
                refs[name] = {"boxes": boxes, "first": first, "features": feats.float(), "g": g, "next": run_out["state"].float(), "N": N}
                looks[policy].append({"name": name, "fixations": f, "index": i, "tokens": int(boxes.shape[0]), "engine_tokens": N, "case": name})
    backbone = model.token_glimpser.encoder.backbone
    angles_original = None
    if hasattr(type(backbone), "token_angles"):
        angles_original, angles = token_angles_for(type(backbone))
        type(backbone).token_angles = angles
    names = [m["name"] for p in wanted for m in looks[p]]
    first_name = names[0]
    keys = [k for k, v in refs[first_name]["g"].items() if torch.is_tensor(v)]
    dtypes = {k: refs[first_name]["g"][k].dtype for k in keys}
    as_trt = lambda v: v.to(torch.int32) if v.dtype in (torch.bool, torch.int64) else v

    def inputs(r):
        """A look's engine inputs padded to its engine size: encode (boxes, first, valid) and update (features, geometry)."""
        boxes, valid, geo = padded(r["boxes"], r["first"], r["g"], keys, r["N"])
        n = r["boxes"].shape[0]
        feats = torch.cat([r["features"], r["features"][:, :1].expand(1, r["N"] - n, -1)], 1) if r["N"] > n else r["features"]
        return boxes, valid, [feats, *[as_trt(geo[k]) for k in keys]]

    accuracy = {"encode_patched_torch_vs_package": {}, "encode_onnxruntime_vs_package": {}, "update_patched_torch_vs_run": {}}
    try:
        encode = BoxesEncode(model, W).eval()
        update = Update(Look(model, sys.modules[type(model.glimpser.fov).__module__]), keys, dtypes, {}).eval()
        sizes = sorted({refs[name]["N"] for name in names})
        first_of = {N: next(name for name in names if refs[name]["N"] == N) for N in sizes}
        with patched(model, Look(model, sys.modules[type(model.glimpser.fov).__module__])):
            r = refs[first_name]
            boxes, valid, upd = inputs(r)
            encode_graphs = None      # None: one graph with the token axis dynamic; else one fixed-size graph per engine size
            try:
                export_graph(encode, (scene_i32, boxes, r["first"], valid), ["scene", "boxes", "first", "valid"], ["features"], out / "multi_encode.onnx",
                             dynamic={"boxes": {0: "n"}, "valid": {0: "n"}, "features": {1: "n"}})
            except Exception as error:      # noqa: BLE001 - an exporter that cannot keep the token axis symbolic (PE's rotation)
                print(f"the token-set encode does not export with a dynamic token axis ({type(error).__name__}: {error}); one graph per engine size", flush=True)
                encode_graphs = {}
                for N in sizes:
                    rb, rv, _ = inputs(refs[first_of[N]])
                    export_graph(encode, (scene_i32, rb, refs[first_of[N]]["first"], rv), ["scene", "boxes", "first", "valid"], ["features"],
                                 out / f"multi_encode_n{N}.onnx")
                    encode_graphs[N] = f"multi_encode_n{N}.onnx"
            attrs = dict(encode.window.attrs)
            token_axis = {k: {1: "n"} for k, t in zip(["features", *keys], upd) if t.dim() >= 2 and t.shape[1] == upd[0].shape[1]}
            export_graph(update, (canvas0, *upd), ["canvas", "features", *keys], ["next_canvas"], out / "multi_update.onnx", dynamic=token_axis)
            used = graph_inputs(out / "multi_update.onnx")
            for name in names:
                r = refs[name]
                n = r["boxes"].shape[0]
                boxes, valid, upd = inputs(r)
                got = encode(scene_i32, boxes, r["first"], valid)
                accuracy["encode_patched_torch_vs_package"][name] = stats(got[:, :n].numpy(), r["features"].numpy())
                ins = dict(zip(["features", *keys], upd))
                accuracy["update_patched_torch_vs_run"][name] = stats(update(canvas0, *ins.values()).numpy(), r["next"].numpy())
                # the first layout of each case and number of fixations keeps the encode's padded output as its reference (run.compared)
                save_case(cases, name, {"scene": scene_i32, "boxes": boxes, "first": r["first"], "valid": valid}, {"features": got} if name.endswith("_i0") else {})
                save_case(cases, f"multi_update_{name}", {"canvas": canvas0, **{k: v for k, v in ins.items() if k in used}}, {"next_canvas": r["next"]})
        for p in wanted:      # the exported encode (the window as plain products) on onnxruntime, one layout of each F of each policy
            for m in looks[p]:
                if m["index"] == 0:
                    r = refs[m["name"]]
                    boxes, valid, _ = inputs(r)
                    graph = out / (encode_graphs[r["N"]] if encode_graphs else "multi_encode.onnx")
                    o = ort_outputs(graph, {"scene": scene_i32, "boxes": boxes, "first": r["first"], "valid": valid})
                    accuracy["encode_onnxruntime_vs_package"][m["name"]] = stats(o[0][:, :r["boxes"].shape[0]], r["features"].numpy())
        for graph in (encode_graphs.values() if encode_graphs else ["multi_encode.onnx"]):
            window_graph(out / graph, out / graph.replace(".onnx", "_trt.onnx"), attrs)
        plugin_graph(out / "multi_update.onnx", out / "multi_update_trt.onnx")
        shapes = {k: "x".join("{}" if (j == 1 and k in token_axis) else str(d) for j, d in enumerate(t.shape))
                  for k, t in zip(["features", *keys], upd) if k in used}
    finally:
        if angles_original is not None:
            type(backbone).token_angles = angles_original
    encode_spec = {"graph": "multi_encode_trt.onnx", "shapes": {"boxes": "{}x3", "valid": "{}"}, "window": attrs} if not encode_graphs else \
        {"graphs": {str(N): g.replace(".onnx", "_trt.onnx") for N, g in encode_graphs.items()}, "window": attrs}
    return {"encode": encode_spec,
            "update": {"graph": "multi_update_trt.onnx", "shapes": shapes},
            "multis": [{"looks": looks[p], "case": policies.multi_case(p), "policy": p, "policies": [p], "counts": sorted({m["tokens"] for m in looks[p]}),
                        "engine_tokens": {str(f): ENGINE_TOKENS[policies.multi_case(p)][f] for f in sorted({1, 2, policies.MAX_FIXATIONS})}}
                       for p in wanted],
            "accuracy": accuracy,
            "method": "the layout an input, one engine of the encode and one of the canvas update per case and number of fixations, at the most "
                      "tokens such a look can hold (ENGINE_TOKENS), every look padded to it and the padding masked"}


@torch.no_grad()
def run(record: dict, folder: Path, out: Path, passes: int | None = None, only: set[str] | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    adapter = Adapter(folder, record, "cpu")
    torch.set_num_threads(16)
    if passes:
        adapter.set_passes(passes)
    model = package_model(adapter)
    frozen(adapter.model)
    frozen(model)
    fovea_module = sys.modules[type(model.glimpser.fov).__module__]
    count = Counter(model, adapter)
    plan = {"model_id": record["model_id"], "passes": int(model.passes), "tokens": adapter.tokens,
            "cut": "benchmark token cut" if isinstance(adapter.model, cut.TokenCut) else "the model's own glimpser", **look_counts(adapter, count)}
    if only:      # only these policies: the single looks of the others, and their token counts, are not exported
        plan["policies"] = {p: v for p, v in plan["policies"].items() if p in only}
        used = {n for rows in plan["policies"].values() for seq in rows for n in seq}
        plan["fixations"] = {n: f for n, f in plan["fixations"].items() if int(n) in used} if used else \
            {str(n): f for n, f in list(plan["fixations"].items())[:1]}      # none: one look, for the read's canvas
    width, height = adapter.reference_size()
    # One look engine for every single-fixation look (compiled code differs only by model, strategy and fixations a look): at the most
    # tokens a look can keep inside the scene, over every fixation place, each look's tokens kept as its own run keeps them up to that
    # number (the stable order of the valid mask: its own tokens first, then masked ones).
    single = single_most_tokens(count, width, height)
    plan["single_engine_tokens"] = single["tokens"]
    plan["fixations"] = {str(single["tokens"]): single["fixation"]}
    ns = [single["tokens"]]
    gen = torch.Generator().manual_seed(0)
    scene_u8 = torch.randint(0, 256, (1, 3, height, width), dtype=torch.uint8, generator=gen)
    centre = torch.tensor([[[width // 2, height // 2]]])
    first = adapter.model.run(scene_u8, centre, [1], state=None, return_canvas=False)
    canvas0 = first["state"].float()
    look, read = Look(model, fovea_module, own_valid(adapter, model)).eval(), Read(adapter, model, scene_u8, centre).eval()
    checks = [ns[0], ns[len(ns) // 2], ns[-1]]
    refs = {}
    for n in checks:      # the model's run() unchanged: the next canvas and the read after one look of n tokens
        fix = torch.tensor([[plan["fixations"][str(n)]]])
        o = adapter.model.run(scene_u8, fix, [1], state=canvas0.clone(), return_canvas=False)
        refs[n] = (fix[0], o["state"].float(), o["features"][:, 0].float(), o.get("cls")[:, 0].float() if o.get("cls") is not None else None)
    scene_i32 = scene_u8.to(torch.int32)
    with patched(model, look):
        mid = checks[1]
        example = (scene_i32, refs[mid][0].to(torch.int32), torch.zeros(mid), canvas0)
        ops_look = export_graph(look, example, ["scene", "fix", "nsel", "canvas"], ["next_canvas"], out / "look.onnx", dynamic={"nsel": {0: "n"}})
        read_out = ["features", "cls"] if getattr(model, "cls", False) else ["features"]
        ops_read = export_graph(read, (refs[mid][1],), ["canvas"], read_out, out / "read.onnx")
        torch_check = {str(n): stats(look(scene_i32, refs[n][0].to(torch.int32), torch.zeros(n), canvas0).numpy(), refs[n][1].numpy()) for n in checks}
        # the look in two parts, each its own engine (the canvas update apart from the tokens and encoder): one engine of the whole look
        # does not always build in the Nano's memory
        f_mid, g_mid = look.glimpse(scene_i32, refs[mid][0].to(torch.int32), torch.zeros(mid))
        keys = [k for k, v in g_mid.items() if torch.is_tensor(v)]
        dtypes = {k: g_mid[k].dtype for k in keys}
        encode = Encode(look, keys).eval()
        update = Update(look, keys, dtypes, {k: v for k, v in g_mid.items() if not torch.is_tensor(v)}).eval()
        enc_mid = encode(scene_i32, refs[mid][0].to(torch.int32), torch.zeros(mid))
        token_axis = {name: {1: "n"} for name, t in zip(["features", *keys], enc_mid) if t.dim() >= 2 and t.shape[1] == mid}
        part_inputs = {name: "x".join("{}" if (i == 1 and name in token_axis) else str(d) for i, d in enumerate(t.shape))
                       for name, t in zip(["features", *keys], enc_mid)}
        ops_encode = export_graph(encode, (scene_i32, refs[mid][0].to(torch.int32), torch.zeros(mid)), ["scene", "fix", "nsel"], ["features", *keys],
                                  out / "encode.onnx", dynamic={"nsel": {0: "n"}, **token_axis})
        ops_update = export_graph(update, (canvas0, *enc_mid), ["canvas", "features", *keys], ["next_canvas"], out / "update.onnx", dynamic=token_axis)
        used = graph_inputs(out / "update.onnx")       # an input the canvas update does not read is not in its graph
        part_inputs = {k: v for k, v in part_inputs.items() if k in used}
        encoded = {n: encode(scene_i32, torch.tensor([plan["fixations"][str(n)]], dtype=torch.int32), torch.zeros(n)) for n in ns}
        split_check = {str(n): stats(update(canvas0, *encoded[n]).numpy(), refs[n][1].numpy()) for n in checks}
    accuracy = {"look_patched_torch_vs_run": torch_check, "look_onnxruntime_vs_run": {}, "read_onnxruntime_vs_run": {},
                "parts_patched_torch_vs_run": split_check, "parts_onnxruntime_vs_run": {}}
    for n in checks:
        got = ort_outputs(out / "look.onnx", {"scene": scene_i32, "fix": refs[n][0].to(torch.int32), "nsel": torch.zeros(n), "canvas": canvas0})[0]
        accuracy["look_onnxruntime_vs_run"][str(n)] = stats(got, refs[n][1].numpy())
        enc = ort_outputs(out / "encode.onnx", {"scene": scene_i32, "fix": refs[n][0].to(torch.int32), "nsel": torch.zeros(n)})
        got = ort_outputs(out / "update.onnx", {"canvas": canvas0, **{name: torch.from_numpy(a) for name, a in zip(["features", *keys], enc) if name in used}})[0]
        accuracy["parts_onnxruntime_vs_run"][str(n)] = stats(got, refs[n][1].numpy())
        got = ort_outputs(out / "read.onnx", {"canvas": refs[n][1]})
        accuracy["read_onnxruntime_vs_run"][str(n)] = {"features": stats(got[0], refs[n][2].numpy()), **({"cls": stats(got[1], refs[n][3].numpy())} if len(got) > 1 else {})}
    replaced = plugin_graph(out / "look.onnx", out / "look_trt.onnx")
    plugin_graph(out / "encode.onnx", out / "encode_trt.onnx")
    plugin_graph(out / "update.onnx", out / "update_trt.onnx")
    cases = out / "cases"
    cases.mkdir(exist_ok=True)
    for n in ns:          # the timing input of each count: a real look of exactly n tokens
        fix = torch.tensor([plan["fixations"][str(n)]], dtype=torch.int32)
        outputs = {"next_canvas": refs[n][1]} if n in refs else {}
        save_case(cases, f"look_n{n}", {"scene": scene_i32, "fix": fix, "nsel": torch.zeros(n), "canvas": canvas0}, outputs)
        save_case(cases, f"encode_n{n}", {"scene": scene_i32, "fix": fix, "nsel": torch.zeros(n)},
                  {"features": encoded[n][0]} if n in refs else {})
        save_case(cases, f"update_n{n}", {"canvas": canvas0, **{k: v for k, v in zip(["features", *keys], encoded[n]) if k in used}}, outputs)
    save_case(cases, "read", {"canvas": refs[mid][1]}, {"features": refs[mid][2], **({"cls": refs[mid][3]} if refs[mid][3] is not None else {})})
    worst = max(v["rel_rms"] for v in accuracy["look_onnxruntime_vs_run"].values())
    multi_wanted = [p for p in policies.MULTI if (only is None and p == "Obj-MF-Overlap") or (only and p in only)]
    found = export_multi(adapter, model, scene_u8, canvas0, out, multi_wanted)
    plan["multis"] = found["multis"] if found else []
    plan["multi"] = plan["multis"][0] if plan["multis"] else None
    if found:
        plan.update({"multi_encode": found["encode"], "multi_update": found["update"], "multi_method": found["method"]})
        accuracy["multi"] = found["accuracy"]
    if only and not plan["policies"]:
        ns, checks = [], []
    plan.update({"counts": ns, "checked_counts": checks, "scene_wh": [width, height], "look_graph": "look_trt.onnx", "read_graph": "read.onnx",
                 "parts": [{"name": "encode", "graph": "encode_trt.onnx", "shapes": {"nsel": "{}"}},
                           {"name": "update", "graph": "update_trt.onnx", "shapes": part_inputs}],
                 "field_nodes_replaced": replaced, "ops": {"look": ops_look, "encode": ops_encode, "update": ops_update, "read": ops_read},
                 "accuracy": accuracy, "opset": OPSET})
    (out / "plan.json").write_text(json.dumps(plan, indent=1))
    print(f"nano export {record['model_id']}: {len(ns)} token counts {f'{ns[0]}..{ns[-1]}' if ns else ''}, look graph vs run() worst rel rms {worst:.2e}, "
          f"read {max(v['features']['rel_rms'] for v in accuracy['read_onnxruntime_vs_run'].values()):.2e}", flush=True)
    return plan


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--record", required=True)
    parser.add_argument("--folder", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--passes", type=int, default=None)
    parser.add_argument("--policies", default="", help="comma-separated look policies to export alone")
    args = parser.parse_args(argv)
    run(json.loads(Path(args.record).read_text()), Path(args.folder), Path(args.out), args.passes, {p for p in args.policies.split(",") if p} or None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
