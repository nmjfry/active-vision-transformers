"""SUBMISSION.md section 2, enforced: a model computes only the tokens that can change its output. A token a model masks out (one
lying outside the scene, say) is taken as not there in evaluation, so its compute must not be spent or counted, whatever run() does.

The check (masked_keys): run() at batch 1 over looks at the scene's corners and centre, with torch.nn.functional.
scaled_dot_product_attention watched; a key that is masked for every query of a call is a token the model computes and then ignores.
Masks given as attn_mask (boolean, or float with -inf) are seen; masking written into plain products is not, and stays the
submitter's duty under the rule.

The cut (CUTS): for code whose glimpse the benchmark knows how to cut, the model is run with only the valid tokens of each look,
outputs unchanged, in every job (the scored runs, FLOPs and latency). A model with masked tokens and no cut stops the job. enforce()
does both, and Adapter calls it when it loads a model.

The avit cut: that package computes all tokens of a foveated glimpse (its field is 1,280 px whatever the scene) and masks the
ones outside the scene. The cut replaces the model's glimpser: the looks come to run() on the CPU (SUBMISSION.md section 2), so the
number n of tokens to keep is counted there from the package's own Fovea.valid on CPU copies of its tables (for a batch: the tokens
inside any of its scenes, masked as before for the others), and on the device the same mask gives the kept indices by a stable sort
cut to n, a fixed size, so no GPU value is read. The kept tokens go through the package's steps: the field's integral image (cut by
indexing), the tokens' block means, the encoder with its token-indexed tables cut to the kept tokens (every per-token buffer of its
backbone: the RoPE rows, and for a PE-Spatial teacher also the places its absolute position table is read at; bench/teachers.py), the
size term the glimpser adds before the encoder if the model has it, and the canvas update with the kept tokens' geometry.

Capturable glimpses (capturable): avit code that drops the tokens outside the scene itself computes no masked token and needs
no cut, but reads GPU values in Python to do it (the field's corner, the number of tokens kept, and for looks of token sets whether every
layout is at the scene's side), which a CUDA graph cannot capture. job/latency.py runs such a model with the same steps taking those
values from the host, outputs unchanged; the scored jobs run its own code. The token sets' RoPE angles write the size rotation's pairs
through a boolean mask (FoveatedDINOv3.tok_pick), which finds its places on the GPU and reads their number back; the latency job gives
the mask as the indices of its places, in their order, the same write."""
from __future__ import annotations

import contextlib
import copy
import importlib
import sys

import numpy as np
import torch
import torch.nn.functional as F

from .. import policies
from .adapter import takes_case


@contextlib.contextmanager
def watched_attention():
    """Every scaled_dot_product_attention call inside: per call with a mask, the number of keys masked for every query (most over the
    batch). Yields the list it fills."""
    found: list[int] = []
    plain = F.scaled_dot_product_attention

    def watch(query, key, value, attn_mask=None, *args, **kwargs):
        if attn_mask is not None:
            allowed = attn_mask if attn_mask.dtype == torch.bool else attn_mask > float("-inf")
            seen = allowed.any(-2)                                            # (..., keys): seen by at least one query
            found.append(int((~seen).reshape(-1, seen.shape[-1]).sum(-1).max()))
        return plain(query, key, value, attn_mask, *args, **kwargs)

    F.scaled_dot_product_attention = watch
    try:
        yield found
    finally:
        F.scaled_dot_product_attention = plain


def check_looks(adapter, size=None) -> torch.Tensor:
    """(1, 5, 2 or 3) looks on the CPU: the four corners and the centre, small windows for a window model. size: (W, H) of a scene that
    is not the square one."""
    looks = np.array([[-1.0, -1.0, 0.25], [-1.0, 1.0, 0.25], [1.0, -1.0, 0.25], [1.0, 1.0, 0.25], list(policies.FULL)], dtype=np.float32)
    return torch.as_tensor(adapter.places(looks[None], size), dtype=torch.float32 if adapter.window else torch.long)


@torch.no_grad()
def masked_keys(adapter) -> int:
    """The most keys any attention call of run() masks for every query, over looks at the corners and the centre (0: none), on the
    scene compute is measured on (Adapter.reference_size: the square scene, or a native-aspect model's 16:9 frame)."""
    width, height = adapter.reference_size()
    size = (width, height) if adapter.native else None
    scene = torch.randint(0, 256, (1, 3, height, width), dtype=torch.uint8, generator=torch.Generator().manual_seed(0))
    with watched_attention() as found:
        adapter.model.run(scene, check_looks(adapter, size), [5], state=None, return_canvas=False)
    return max(found, default=0)


# The avit cut.

def avit_model(obj, seen=None, depth=0):
    """The avit Model the loaded object holds (itself, an attribute, or theirs): one with a glimpser over a Fovea and an
    encoder whose RoPE tables are by token index. None if there is none."""
    seen = set() if seen is None else seen
    if id(obj) in seen or depth > 3 or obj is None or isinstance(obj, (str, bytes, int, float, bool, torch.Tensor)):
        return None
    seen.add(id(obj))
    glimpser = getattr(obj, "glimpser", None)
    fov, encoder = getattr(glimpser, "fov", None), getattr(glimpser, "encoder", None)
    if fov is not None and encoder is not None and hasattr(fov, "idx") and hasattr(fov, "valid") and hasattr(getattr(encoder, "backbone", None), "cos") \
            and type(fov).__module__.endswith("fovea") and hasattr(sys.modules[type(fov).__module__], "geometry"):
        return obj
    for value in getattr(obj, "__dict__", {}).values():
        found = avit_model(value, seen, depth + 1)
        if found is not None:
            return found
    return None


class ValidGlimpser:
    """The model's glimpser with only the valid tokens of each look computed (module docstring). counts: the kept-token counts of
    the current run() call's looks, in order, set by TokenCut.run."""

    def __init__(self, model):
        self.model, self.original = model, model.glimpser
        self.fov, self.encoder = model.glimpser.fov, model.glimpser.encoder
        self.fovea = sys.modules[type(self.fov).__module__]
        self.host = copy.copy(self.fov)
        for name, value in vars(self.fov).items():
            if torch.is_tensor(value):
                setattr(self.host, name, value.cpu())
        self.tables = [i.view(self.fov.N, -1) for i in self.fov.idx]
        self.counts: list[int] = []

    def count(self, fixations: torch.Tensor) -> list[int]:
        """fixations (B, K, 2) long on the CPU -> per look, the number of tokens inside any of the batch's scenes."""
        return [int(self.host.valid(fixations[:, k]).any(0).sum()) for k in range(fixations.shape[1])]

    def field(self, scenes, fix):
        fv = self.fovea
        B, device = scenes.shape[0], scenes.device
        pad = F.pad(scenes, (fv.HALF, fv.HALF, fv.HALF, fv.HALF))
        span = torch.arange(fv.FIELD, device=device)
        rows, cols = fix[:, 1, None] + span, fix[:, 0, None] + span
        win = pad[torch.arange(B, device=device)[:, None, None, None], torch.arange(pad.shape[1], device=device)[None, :, None, None],
                  rows[:, None, :, None], cols[:, None, None, :]]
        return F.pad(win, (1, 0, 1, 0)).cumsum(-1, dtype=torch.int32).cumsum(-2, dtype=torch.int32).flatten(2)

    def __call__(self, scenes, fix, t=None):
        if self.encoder is None or t is not None:       # the oracle tokens of stage 1 are not a benchmark path
            return self.original(scenes, fix, t)
        fov, fv = self.fov, self.fovea
        n = self.counts.pop(0) if self.counts else self.count(fix[:, None].cpu())[0]     # without counts, read them (a sync)
        B = scenes.shape[0]
        valid = fov.valid(fix)
        idx = torch.argsort((~valid.any(0)).to(torch.uint8), stable=True)[:n]
        ii = self.field(scenes, fix)
        a, b, c, d = (ii[:, :, t_[idx].flatten()] for t_ in self.tables)
        tok = ((a - b - c + d).view(B, 3, n, fv.TOKEN, fv.TOKEN).floor_divide(fov.div[:, :, idx])).to(torch.uint8).permute(0, 2, 1, 3, 4).contiguous()
        geometry = {key: (v[:, idx] if torch.is_tensor(v) and v.dim() >= 2 and v.shape[1] == fov.N else v) for key, v in fv.geometry(fov, fix).items()}
        extra = {}
        m = getattr(self.original, "model", None)
        if m is not None and getattr(getattr(m, "c", None), "size_in_enc", False):
            size_feats = sys.modules[type(m).__module__].size_feats
            extra["add"] = m.sz(size_feats(geometry["size"]).to(m.sz.weight.dtype))
        backbone = self.encoder.backbone
        # Every table the backbone holds per glimpse token, cut to the kept ones: cos and sin (RoPE), and any other (FoveatedPE's u, the
        # places its absolute position table is read at). Cutting only cos and sin would leave such a table on the first n tokens.
        tables = {name: value for name, value in backbone.named_buffers(recurse=False) if value.dim() >= 1 and value.shape[0] == fov.N}
        for name in ("cos", "sin"):
            tables.setdefault(name, getattr(backbone, name))
        for name, value in tables.items():
            setattr(backbone, name, value[idx])
        try:
            features = self.encoder(tok, valid[:, idx], **extra)
        finally:
            for name, value in tables.items():
                setattr(backbone, name, value)
        return features, geometry


class TokenCut:
    """The loaded model with a cut installed: run() counts each look's kept tokens on the host, then calls the model's own run()."""

    def __init__(self, inner, glimpser: ValidGlimpser, name: str):
        self.inner, self.glimpser, self.cut_name = inner, glimpser, name

    def run(self, scenes, fixations, counts, state=None, **kwargs):
        if kwargs.get("case") is not None or kwargs.get("boxes") is not None:      # looks of token sets (policies.MULTI): not the glimpser's
            return self.inner.run(scenes, fixations, counts, state=state, **kwargs)
        fx = torch.as_tensor(fixations)
        fx = fx[None] if fx.dim() == 2 else fx
        host = self.glimpser.host
        if hasattr(host, "set_scene"):        # a package that takes scenes of other sizes (a native-aspect model): count on this scene's
            host.set_scene(scenes.shape[-1], scenes.shape[-2])      # frame; the model's run() sets its own Fovea to the same
        self.glimpser.counts = self.glimpser.count((fx if fx.device.type == "cpu" else fx.cpu()).long())
        return self.inner.run(scenes, fixations, counts, state=state, **kwargs)

    def __getattr__(self, name):
        return getattr(self.inner, name)


def install_avit(adapter) -> bool:
    model = avit_model(adapter.model)
    if model is None:
        return False
    glimpser = ValidGlimpser(model)
    model.glimpser = glimpser
    adapter.model = TokenCut(adapter.model, glimpser, "avit glimpse")
    return True


CUTS = {"avit glimpse": install_avit}


def enforce(adapter) -> dict:
    """Checks the loaded model and, if it computes masked tokens, installs a cut it knows; stops the job when there is none or the
    cut leaves masked tokens. Returns what the job records ("tokens")."""
    before = masked_keys(adapter)
    if before == 0:
        return {"masked_keys": 0, "cut": None}
    for name, install in CUTS.items():
        if install(adapter):
            after = masked_keys(adapter)
            if after:
                raise SystemExit(f"the {name} cut left {after} masked keys in an attention call: the model's tokens are not cut as the benchmark "
                                 "expects (SUBMISSION.md section 2)")
            print(f"tokens: run() computes up to {before} tokens it masks out; the benchmark runs it through the {name} cut, which computes only "
                  "the valid tokens (SUBMISSION.md section 2)", flush=True)
            return {"masked_keys": before, "cut": name}
    raise SystemExit(f"run() computes up to {before} tokens it masks out in an attention call, and the benchmark has no cut for this code: compute only "
                     "the tokens that can change the output (SUBMISSION.md section 2, Outputs)")


# Capturable glimpses, for job/latency.py, which captures run() as a CUDA graph: no GPU value may be read in Python during the capture.

class DropGlimpser(ValidGlimpser):
    """avit code whose glimpser drops the tokens outside the scene itself (its Glimpser.drop, the encoder given the kept
    tokens' pattern indices idx): it computes no masked token, so no cut is installed, but its glimpse reads two GPU values, the field's
    corner (Fovea.tokens slices the padded scene at int(fix)) and the number of tokens kept (encoder.drop_outside), so run() cannot be
    captured. This is the same glimpse with both taken from the host: the count of each look's valid tokens, the batch's largest, made
    on the CPU looks as the cut's, and the field cut by indexing. The kept tokens, their order and the encoder's call are the package's,
    so the outputs are the same."""

    def count(self, fixations: torch.Tensor) -> list[int]:
        """fixations (B, K, 2) long on the CPU -> per look, the most valid tokens of a scene (drop_outside's M)."""
        return [max(1, int(self.host.valid(fixations[:, k]).sum(1).max())) for k in range(fixations.shape[1])]

    def __call__(self, scenes, fix, t=None, side=None):
        if self.encoder is None or t is not None or side is not None:      # the oracle tokens, or a zoomed glimpse: the package's own
            return self.original(scenes, fix, t) if side is None else self.original(scenes, fix, t, side)
        fov, fv = self.fov, self.fovea
        n = self.counts.pop(0) if self.counts else self.count(fix[:, None].cpu())[0]     # without counts, read them (a sync)
        B, N = scenes.shape[0], fov.N
        g = fv.geometry(fov, fix)
        ii = self.field(scenes, fix)
        a, b, c, d = (ii[:, :, i] for i in fov.idx)
        tok = ((a - b - c + d).view(B, 3, N, fv.TOKEN, fv.TOKEN).floor_divide(fov.div)).to(torch.uint8).permute(0, 2, 1, 3, 4).contiguous()
        idx = torch.argsort((~g["valid"]).to(torch.int8), dim=1, stable=True)[:, :n]       # drop_outside at M = n
        take = lambda v: torch.gather(v, 1, idx.view(B, n, *([1] * (v.dim() - 2))).expand(B, n, *v.shape[2:]))
        g = {key: (take(v) if torch.is_tensor(v) and v.dim() >= 2 and v.shape[:2] == (B, N) else v) for key, v in g.items()}
        m = self.original.model
        extra = {}
        if m is not None and getattr(getattr(m, "c", None), "size_in_enc", False):
            extra["add"] = m.sz(sys.modules[type(m).__module__].size_feats(g["size"]).to(m.sz.weight.dtype))
        return self.encoder(take(tok), g["valid"], idx=idx, **extra), g


def host_tokens(sets, scenes, layouts):
    """avit tokensets.tokens (the module given as sets) with its one GPU read, whether every layout is at the scene's own
    side, made on the host from the layouts; every other step is the package's."""
    dev = scenes.device
    S = scenes.shape[-1]
    B = len(layouts)
    M = max(1, max(len(L) for L in layouts))
    tok = torch.zeros(B, M, 3, 16, 16, dtype=torch.uint8, device=dev)
    rows = []
    for b, L in enumerate(layouts):
        n = len(L)
        assert n > 0, f"an empty layout ({L.case})"
        tok[b, :n] = sets.box_tokens(sets.resized(scenes[b], L.Sr), L.boxes)
        rows.append((np.concatenate([L.boxes, np.repeat(L.boxes[:1], M - n, 0)], 0), n, L))
    x0 = torch.from_numpy(np.stack([r[0][:, 0] for r in rows])).to(dev)
    y0 = torch.from_numpy(np.stack([r[0][:, 1] for r in rows])).to(dev)
    s = torch.from_numpy(np.stack([r[0][:, 2] for r in rows])).to(dev)
    if all(r[2].Sr == S for r in rows):
        ctr = torch.stack([x0 + s // 2, y0 + s // 2], -1).float()
        size = s.float()
    else:
        ze = (S / torch.tensor([r[2].Sr for r in rows], device=dev).float())[:, None]
        ctr = torch.stack([x0.float() * ze, y0.float() * ze], -1) + (s.float() * ze)[..., None] / 2
        size = s.float() * ze
    pos = torch.stack([ctr[..., 1], ctr[..., 0]], -1) / S * 2 - 1
    valid = torch.arange(M, device=dev)[None] < torch.tensor([r[1] for r in rows], device=dev)[:, None]
    level = torch.from_numpy(np.stack([sets.level_of(r[0][:, 2]) for r in rows])).to(dev)
    f0 = torch.from_numpy(np.stack([r[2].fr[0] for r in rows])).to(dev)
    rel = torch.stack([x0 + s // 2 - f0[:, None, 0], y0 + s // 2 - f0[:, None, 1]], -1).float()
    return tok, {"valid": valid, "pos": pos, "ctr": ctr, "size": size, "level": level}, rel, size


class PinnedRing:
    """Pinned host buffers taken in turn for the host-to-device copy of each look's packed layout: a copy from pinned memory can go
    without the host's wait (non_blocking), and a buffer is filled again only once its last copy has finished (its event)."""

    def __init__(self, size: int = 8):
        self.buffers, self.events, self.next = [None] * size, [None] * size, 0

    def copy(self, array: np.ndarray, device) -> torch.Tensor:
        i = self.next
        self.next = (i + 1) % len(self.buffers)
        if self.events[i] is not None:
            self.events[i].synchronize()
        if self.buffers[i] is None or self.buffers[i].numel() < array.size:
            self.buffers[i] = torch.empty(max(array.size, 4096), dtype=torch.int64).pin_memory()
        host = self.buffers[i][:array.size]
        host.numpy()[:] = array
        out = host.to(device, non_blocking=True)
        self.events[i] = torch.cuda.Event()
        self.events[i].record()
        return out


def scene_integral(scenes: torch.Tensor) -> torch.Tensor:
    """(B, 3, S, S) uint8 -> (B, 3, (S + 1)^2) int32: the scene's integral image with a zero first row and column (its sums fit int32)."""
    return F.pad(scenes.to(torch.int32), (1, 0, 1, 0)).cumsum(-1, dtype=torch.int32).cumsum(-2, dtype=torch.int32).flatten(2)


def device_tokens(ii: torch.Tensor, S: int, packed: torch.Tensor, M: int, sides: torch.Tensor):
    """tokensets.tokens for looks at the scene's own side (zoom 1), on the device from the scenes' integral image (scene_integral) and
    one packed tensor, int64 [boxes (B, M, 3) x0, y0, side; the looks' first fixations (B, 2); their counts (B,)] -> the same tok,
    geometry, rel and size. Each box's 16 x 16 token is cut from the integral image at its pixel edges clamped to the scene: the same
    sums as the package's integral image of the boxes' window with zeros outside the scene, so the same floor of the means. sides: the
    pattern levels' sides (tokensets.SIDES). One function over M, a symbolic size when compiled (job/latency.py compiled_dynamic)."""
    B = ii.shape[0]
    boxes = packed[:B * M * 3].view(B, M, 3)
    f0 = packed[B * M * 3:B * M * 3 + 2 * B].view(B, 2)
    counts = packed[B * M * 3 + 2 * B:B * M * 3 + 3 * B]
    x0, y0, s = boxes[..., 0], boxes[..., 1], boxes[..., 2]
    st = s // 16
    ar = torch.arange(17, device=ii.device)
    xs = torch.clamp(x0[..., None] + st[..., None] * ar, 0, S)              # (B, M, 17) each token pixel's edges, inside the scene
    ys = torch.clamp(y0[..., None] + st[..., None] * ar, 0, S)
    W1 = S + 1

    def at(r, c):          # (B, M, 16, 16) flat places in the integral image
        return (r[..., :, None] * W1 + c[..., None, :]).flatten(1)

    def take(r, c):
        return torch.gather(ii, 2, at(r, c)[:, None].expand(B, 3, -1))

    a = take(ys[..., 1:], xs[..., 1:])
    b = take(ys[..., 1:], xs[..., :-1])
    c = take(ys[..., :-1], xs[..., 1:])
    d = take(ys[..., :-1], xs[..., :-1])
    valid = torch.arange(M, device=ii.device)[None] < counts[:, None]
    tok = (a - b - c + d).view(B, 3, M, 16, 16).floor_divide((st * st).to(torch.int32)[:, None, :, None, None]).to(torch.uint8).permute(0, 2, 1, 3, 4)
    tok = tok * valid[:, :, None, None, None].to(torch.uint8)       # a padded look's extra tokens are zeros, as tokensets.tokens leaves them
    ctr = torch.stack([x0 + s // 2, y0 + s // 2], -1).float()
    size = s.float()
    pos = torch.stack([ctr[..., 1], ctr[..., 0]], -1) / S * 2 - 1
    level = (torch.log2(s.double())[..., None] - torch.log2(sides.double())).abs().argmin(-1)
    rel = torch.stack([x0 + s // 2 - f0[:, None, 0], y0 + s // 2 - f0[:, None, 1]], -1).float()
    return tok.contiguous(), {"valid": valid, "pos": pos, "ctr": ctr, "size": size, "level": level}, rel, size


class HostTokenSets:
    """avit's TokenSetGlimpser (the looks of policies.MULTI) with its tokens made by host_tokens; its call otherwise."""

    def __init__(self, original, sets):
        self.original, self.sets = original, sets
        self.encoder, self.model = original.encoder, original.model
        self.ring = PinnedRing()
        self.sides = None
        self.make = device_tokens          # job/latency.py compiles it with dynamic shapes

    def pack(self, layouts, S: int) -> tuple[np.ndarray, int]:
        """The looks' layouts as one int64 array for device_tokens (boxes padded with each scene's first box, as tokensets.tokens pads)."""
        M = max(1, max(len(L) for L in layouts))
        boxes = np.stack([np.concatenate([L.boxes, np.repeat(L.boxes[:1], M - len(L), 0)], 0) for L in layouts]).astype(np.int64)
        first = np.stack([np.asarray(L.fr[0], dtype=np.int64) for L in layouts])
        return np.concatenate([boxes.ravel(), first.ravel(), np.array([len(L) for L in layouts], dtype=np.int64)]), M

    def tokens(self, scenes, layouts):
        """tokensets.tokens: on the device from one copy of the packed layouts when every look is at the scene's own side (zoom 1),
        else host_tokens."""
        S = scenes.shape[-1]
        if any(L.Sr != S or len(L) == 0 for L in layouts):
            return host_tokens(self.sets, scenes, layouts)
        if self.sides is None or self.sides.device != scenes.device:
            self.sides = torch.as_tensor(np.asarray(self.sets.SIDES, dtype=np.float64), device=scenes.device)
        packed, M = self.pack(layouts, S)
        return self.make(scene_integral(scenes), S, self.ring.copy(packed, scenes.device), M, self.sides)

    def __call__(self, scenes, fix, t=None, side=None, layouts=None):
        if layouts is None:
            return self.original(scenes, fix, t, side, layouts)
        tok, g, rel, size = self.tokens(scenes, layouts)
        m = self.model
        add = m.sz(sys.modules[type(m).__module__].size_feats(g["size"]).to(m.sz.weight.dtype)) if m is not None and m.c.size_in_enc else None
        return self.encoder(tok, g["valid"], add=add, size=size, ctr=rel), g


def indexed_picks(model) -> list:
    """Every boolean tok_pick buffer of the model's encoder (the token sets' size rotation pairs) given as the indices of its places, in
    order: the same write without the mask's read of the GPU. Returns (module, mask) pairs to put back."""
    encoder = getattr(model.glimpser, "encoder", None)
    swapped = []
    for module in encoder.modules() if isinstance(encoder, torch.nn.Module) else ():
        mask = module._buffers.get("tok_pick")
        if mask is not None and mask.dtype == torch.bool:
            module._buffers["tok_pick"] = mask.nonzero().squeeze(1)
            swapped.append((module, mask))
    return swapped


def glimpser_model(obj, seen=None, depth=0):
    """The avit Model the loaded object holds, by its parts alone: a glimpser over a Fovea (idx, valid) with an encoder, and a
    canvas model m. avit_model also asks for RoPE tables by token index, which the cut needs and a backbone with absolute
    positions (DINOv2) has not; the capturable glimpses need none."""
    seen = set() if seen is None else seen
    if id(obj) in seen or depth > 3 or obj is None or isinstance(obj, (str, bytes, int, float, bool, torch.Tensor)):
        return None
    seen.add(id(obj))
    glimpser = getattr(obj, "glimpser", None)
    fov = getattr(glimpser, "fov", None)
    if fov is not None and hasattr(fov, "idx") and hasattr(fov, "valid") and getattr(glimpser, "encoder", None) is not None and hasattr(obj, "m"):
        return obj
    for value in getattr(obj, "__dict__", {}).values():
        found = glimpser_model(value, seen, depth + 1)
        if found is not None:
            return found
    return None


@contextlib.contextmanager
def capturable(adapter):
    """Inside: the loaded model's run() made capturable where its avit code reads GPU values (DropGlimpser, HostTokenSets), for
    job/latency.py only; the model's own code again after. Yields what was installed (empty: nothing to do)."""
    model = avit_model(adapter.model) or glimpser_model(adapter.model)
    if model is None or isinstance(model.glimpser, ValidGlimpser):     # not avit code, or the cut, which reads none
        yield []
        return
    before = (adapter.model, model.glimpser, getattr(model, "token_glimpser", None))
    installed = []
    encoder = sys.modules[type(model.glimpser).__module__]
    if takes_case(adapter.model.run) and hasattr(encoder, "TokenSetGlimpser"):     # as Model.run makes it at its first look of token sets
        try:
            original = before[2] or encoder.TokenSetGlimpser(model.glimpser.encoder, model=model.glimpser.model)
        except AssertionError:      # an encoder that takes no token sets (the package says why when such a look is asked for)
            original = None
        if original is not None:
            model.token_glimpser = HostTokenSets(original, importlib.import_module(f"{encoder.__name__.rsplit('.', 1)[0]}.tokensets"))
            installed.append("token sets: tokensets.tokens on the device from one copy of the packed layout (tokens.device_tokens)")
    picks = indexed_picks(model)
    if picks:
        installed.append("token sets: the size rotation's boolean pair mask given as its indices (tokens.indexed_picks)")
    if getattr(model.glimpser, "drop", False):
        model.glimpser = DropGlimpser(model)
        adapter.model = TokenCut(adapter.model, model.glimpser, "avit drop, host counts")
        installed.append("glimpse: the field cut by indexing and the kept tokens counted on the host (tokens.DropGlimpser)")
    try:
        yield installed
    finally:
        for module, mask in picks:
            module._buffers["tok_pick"] = mask
        adapter.model, model.glimpser = before[0], before[1]
        if before[2] is not None:
            model.token_glimpser = before[2]
        elif "token_glimpser" in vars(model):
            del model.token_glimpser
