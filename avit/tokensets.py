"""Token sets: glimpses made of several fixations, level sets, tilings, splits and merges (README, "Several fixations and other
token sets"). The scene's side is passed in (scene).

A glimpse has 1 to 4 fixations, a zoom factor f and a layout case. Its boxes (x0, y0, side) are laid out in the resized frame's
pixels and scaled back by S / Sr to scene pixels for the canvas. The frame is resized by f before the boxes are laid out
(f > 1 enlarges it; Sr = floor(S f + 1e-6), at least 16; area averages to reduce, a bicubic filter to enlarge, as
fovea.resize_scene; a fixation x goes to floor(x Sr / S)). This f is Model.run's zoom (inference.py,
"Zoom"), the paper's zoom factor. The cases:
  single    one fixation's pattern (fovea.foveation_pattern), its boxes that overlap the frame, in pattern order: at f = 1
            the ordinary glimpse
  separate  every fixation's own pattern; boxes of different fixations overlap, and each is kept
  dropped   as separate, but a box is removed when smaller boxes of the other fixations cover all of its part inside the
            frame, and of two identical boxes one is kept (the first fixation's)
  tile64    every pixel gets the smallest box side any fixation's pattern gives it (16 px within 32 px of a fixation, 32 px
            within 64 px, 64 px within 192 px, 96 px within 384 px, 128 px further out), and the frame is covered by squares
            that do not overlap, on a grid from the frame's top-left corner: each 128 px square split into four while any of
            its pixels (inside the frame) needs a smaller side, down to 16 px. The 96 px ring takes 64 px boxes
  tile128   the same, the 96 px ring taking 128 px boxes
  budget    tile64, tile128, dropped or separate (a quarter each), with boxes split into four, larger boxes first and among
            boxes of one side the nearest to a fixation first, until the next split would pass the budget: the separate
            patterns' token count times r, r uniform in [1, 2]
  random    single, separate, dropped, tile64 or tile128 (a fifth each), then random merges of four sibling boxes into their
            parent and random splits of boxes into four: first m merges (m uniform from 0 to half the groups that can merge),
            then splits or merges of boxes chosen uniformly until the count is within 3 of a target T, the start's count
            times 2^u, u uniform in [-1, 1]
Box rules. A box's side is a multiple of 16 px, so each pixel of its 16 x 16 token is the mean of a whole square of pixels
(the integral-image rule of fovea.Fovea.tokens). A box is split only if its side is a multiple of 32 (a 96 px box gives 48 px
boxes, which are not split again); four siblings merge only into a parent of at most MAX_SIDE px. Siblings are the four
quarters of a square on the box's own grid: the frame's top-left corner for the tilings, the fixation's level grid for pattern
boxes (at the edges, the quarters that overlap the frame). A box is kept if any part of it lies in the frame; the parts
outside read black, as the pattern's boxes do. A glimpse has at most CAP tokens (4 x 172): beyond it, random merges, then the
boxes farthest from every fixation are removed.

Level sets. The pattern's levels 0 to 4 have sides 16, 32, 64, 96, 128 px on grids of 4, 4, 6, 8, 10 boxes a side; level l's
grid covers the square of half-side R[l] = 32, 64, 192, 384, 640 px around the fixation, and its ring is that grid without the
square of half-side R[l - 1] (ring 0 is level 0's whole grid). A fixation's level set (fill, ring bits), made by:
  band(lo, hi)  the whole grid of level lo in place of the finer levels (2 x 2 boxes of 32 px for lo = 1, 2 x 2 of 64 px for
                lo = 2, 4 x 4 of 96 px for lo = 3, 6 x 6 of 128 px for lo = 4), then the rings lo + 1 to hi as in the pattern;
                nothing outside R[hi]. band(0, 4) is the whole pattern (FULL), in pattern order
  rings(ls)     the rings ls (a non-empty subset of 0..4) as in the pattern, nothing in place of the others
Tokens before boxes outside the frame are dropped (spec_count): [0,0] 16, [0,1] 28, [0,2] 60, [0,3] 108, [0,4] 172; [1,1] 16,
[1,2] 48, [1,3] 96, [1,4] 160; [2,2] 36, [2,3] 84, [2,4] 148; [3,3] 64, [3,4] 128; [4,4] 100. Level sets apply to the cases
single, separate and dropped (dropped removes covered boxes after they are applied). The tilings, budget and random take whole
patterns.

Training (Sampler; train_canvas.py --tile): per glimpse, shared by the batch, a case (PROBS: single 0.30, separate 0.15, dropped
0.15, tile64 0.10, tile128 0.10, budget 0.05, random 0.15), a count of fixations (NFIX_MULTI for separate and dropped,
NFIX_ANY for the others, 1 for single) and a zoom (1 with probability zoom1, else 2^(k/4), k uniform in ZOOM_K: 0.25 to 2);
per scene the extra fixations, uniform in the frame; the first fixation is the trainer's own place. With level sets (levels:
LEVEL_PROBS for LEVEL_KINDS) each fixation of each scene draws its level set in the cases single, separate and dropped, and a
glimpse is first made the ordinary glimpse (single, zoom 1, the whole pattern) with probability q, so that ordinary glimpses are a share
plain (0.15) of all.

Geometry for the canvas (tokens()): valid, pos (row, col in [-1, 1] over the scene), ctr (x, y scene px), size (scene px),
level (0 to 4 for 16, 32, 64, 96, 128 px; other sides the nearest in log2 of the side in the resized frame). For the encoder:
each box's centre relative to the glimpse's first fixation in the resized frame's pixels (as the pattern's places are in the
zoom path), and its side in scene px; at f = 1 a single pattern gives exactly the pattern's places and sides
(encoder.py, "Token sets").

TEST_CONFIGS (evaluate.py --tiling), LEVEL_BANDS and LEVEL_SEQS (evaluate.py --levels), VAL_TILE and VAL_LEVEL_* (the trainer's
validation with --tile and --tile-levels): the test sets and the validation's token sets.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from .fovea import GRIDS, HALF, STRIDES, foveation_pattern

CASES = ("single", "separate", "dropped", "tile64", "tile128", "budget", "random")
PROBS = (0.30, 0.15, 0.15, 0.10, 0.10, 0.05, 0.15)          # per glimpse, the case (Sampler)
NFIX_MULTI = {2: 0.4, 3: 0.3, 4: 0.3}                         # separate, dropped: 2 to 4 fixations
NFIX_ANY = {1: 0.25, 2: 0.3, 3: 0.25, 4: 0.2}                 # tilings, budget, random: 1 to 4
ZOOM_K = tuple(k for k in range(-8, 5) if k != 0)             # f = 2^(k/4) when not 1: 0.25 .. 2 in quarters of a doubling
CAP = 4 * 172
MAX_SIDE = 256
SIDES = np.array([16, 32, 64, 96, 128])
UNION_H = np.array([32, 64, 192, 384, 640])                   # half-width of the square the pattern's levels 0..k cover

# level sets: (fill, bits), fill the level whose whole grid is used (-1: none), bits the rings kept (bit l: ring l)
PATTERN_CASES = ("single", "separate", "dropped")
LEVEL_KINDS = ("full", "outer", "fine", "both", "rings")
LEVEL_PROBS = (0.4, 0.2, 0.2, 0.1, 0.1)
RING_COUNT = (16, 12, 32, 48, 64)


def rings(ls):
    """The rings ls as in the pattern, nothing in place of the others; rings 0..hi is band(0, hi)."""
    bits = sum(1 << int(l) for l in set(ls))
    assert 0 < bits < 32, ls
    return (0, bits & ~1) if bits & 1 else (-1, bits)


def band(lo, hi):
    """The whole grid of level lo, then the rings lo + 1 to hi."""
    assert 0 <= lo <= hi <= 4, (lo, hi)
    return (int(lo), sum(1 << l for l in range(lo + 1, hi + 1)))


FULL = band(0, 4)
BOTH = [(lo, hi) for lo in range(1, 4) for hi in range(lo, 4)]
RING_SETS = [b for b in range(1, 32) if b not in (1, 3, 7, 15, 31)]            # not a band [0, hi]


def spec_name(spec):
    """b<lo><hi> for a band, r<rings> for rings without replacement."""
    fill, bits = spec
    ls = [l for l in range(fill + 1, 5) if bits >> l & 1]
    if fill >= 0 and ls == list(range(fill + 1, fill + 1 + len(ls))):
        return f"b{fill}{fill + len(ls)}"
    assert fill <= 0, spec
    return "r" + "".join(str(l) for l in ([0] if fill == 0 else []) + ls)


def spec_count(spec):
    """Tokens of a level set before boxes outside the frame are dropped."""
    fill, bits = spec
    return (GRIDS[fill] ** 2 if fill >= 0 else 0) + sum(RING_COUNT[l] for l in range(fill + 1, 5) if bits >> l & 1)


_PAT = None


def _pattern():
    """The 5-level pattern relative to the fixation: dx, dy (box corners), side, level, the level grid's start (siblings)."""
    global _PAT
    if _PAT is None:
        corner, stride = foveation_pattern()                                       # fovea.py: STT's pattern, 172 boxes
        co = corner.long().numpy().astype(np.int64)
        sd = stride.long().numpy().astype(np.int64)
        side = 16 * sd
        lev = np.array([STRIDES.index(int(s)) for s in sd], dtype=np.int64)
        org = -(np.array(GRIDS, dtype=np.int64)[lev] * side) // 2
        assert np.array_equal(SIDES[lev], side)
        _PAT = (co[:, 0] - HALF, co[:, 1] - HALF, side, lev, org)
    return _PAT


def resized_side(f, scene):
    """The resized frame's side for the factor f (f > 1 enlarges: zoom in) and the scene's side scene px."""
    return max(16, int(math.floor(scene * f + 1e-6)))


class Boxes:
    """Boxes in the resized frame's pixels: corner x0, y0, side s; ox, oy the origin of the grid their siblings lie on; gid
    the fixation whose pattern they come from (-1: a tiling). numpy int64 arrays of one length."""
    __slots__ = ("x0", "y0", "s", "ox", "oy", "gid")

    def __init__(self, x0, y0, s, ox, oy, gid):
        self.x0, self.y0, self.s, self.ox, self.oy, self.gid = x0, y0, s, ox, oy, gid

    def __len__(self):
        return len(self.s)

    def take(self, m):
        return Boxes(self.x0[m], self.y0[m], self.s[m], self.ox[m], self.oy[m], self.gid[m])

    @staticmethod
    def cat(bs):
        return Boxes(*(np.concatenate([getattr(b, k) for b in bs]) for k in Boxes.__slots__))

    def inside(self, Sr):
        """Boxes with some part in the frame [0, Sr)^2."""
        return ((np.minimum(self.x0 + self.s, Sr) - np.maximum(self.x0, 0)) > 0) & \
               ((np.minimum(self.y0 + self.s, Sr) - np.maximum(self.y0, 0)) > 0)

    def array(self):
        return np.stack([self.x0, self.y0, self.s], 1)


class Layout:
    """One glimpse's token set: boxes (n, 3) int64 x0, y0, side in the resized frame's pixels; fr (F, 2) the fixations there;
    Sr the resized frame's side; f the zoom; case and base (the start layout of budget and random); levels the fixations'
    level sets (None: whole patterns)."""
    __slots__ = ("boxes", "fr", "Sr", "f", "case", "base", "levels")

    def __init__(self, boxes, fr, Sr, f, case, base="", levels=None):
        self.boxes, self.fr, self.Sr, self.f, self.case, self.base, self.levels = boxes, fr, Sr, f, case, base, levels

    def __len__(self):
        return len(self.boxes)

    def reads_per_pixel(self):
        """The area of the boxes inside the frame over the frame's area."""
        b, S = self.boxes, self.Sr
        w = np.minimum(b[:, 0] + b[:, 2], S) - np.maximum(b[:, 0], 0)
        h = np.minimum(b[:, 1] + b[:, 2], S) - np.maximum(b[:, 1], 0)
        return float((w.clip(min=0) * h.clip(min=0)).sum()) / (S * S)


# ------------------------------------------------------------------------------------------------ layouts
def pattern_boxes(fr, j, Sr):
    """The pattern of the fixation fr (2,) (resized px), its boxes that overlap the frame, in pattern order; gid j."""
    dx, dy, side, _, org = _pattern()
    n = len(side)
    b = Boxes(fr[0] + dx, fr[1] + dy, side.copy(), fr[0] + org, fr[1] + org, np.full(n, j, dtype=np.int64))
    return b.take(b.inside(Sr))


_GRID = {}


def level_boxes(fr, j, Sr, spec):
    """The level set spec of the fixation fr (2,) (resized px): the whole grid of level fill (row by row, as the
    pattern orders level 0), then the kept rings in pattern order; the boxes that overlap the frame; gid j."""
    dx, dy, side, lev, org = _pattern()
    fill, bits = spec
    keep = ((bits >> lev) & 1).astype(bool) & (lev > fill)
    parts = []
    if fill >= 0:
        if fill not in _GRID:
            G, s = GRIDS[fill], int(SIDES[fill])
            o = -(G * s) // 2
            gy, gx = np.meshgrid(np.arange(G, dtype=np.int64), np.arange(G, dtype=np.int64), indexing="ij")
            _GRID[fill] = (o + gx.flatten() * s, o + gy.flatten() * s, np.full(G * G, s, dtype=np.int64), o)
        gx0, gy0, gs, o = _GRID[fill]
        n = len(gs)
        parts.append(Boxes(fr[0] + gx0, fr[1] + gy0, gs.copy(), np.full(n, fr[0] + o), np.full(n, fr[1] + o),
                           np.full(n, j, dtype=np.int64)))
    n = int(keep.sum())
    parts.append(Boxes(fr[0] + dx[keep], fr[1] + dy[keep], side[keep].copy(), fr[0] + org[keep], fr[1] + org[keep],
                       np.full(n, j, dtype=np.int64)))
    b = Boxes.cat(parts)
    return b.take(b.inside(Sr))


def separate(fr, Sr, specs=None):
    if specs is not None:                                                          # level sets
        return Boxes.cat([level_boxes(fr[j], j, Sr, specs[j]) for j in range(len(fr))])
    return Boxes.cat([pattern_boxes(fr[j], j, Sr) for j in range(len(fr))])


def _smaller_cover(spec, k):
    """The region a fixation's boxes smaller than level k cover under the level set spec, as at most 2 squares
    with a square hole, (outer, inner) half-widths (inner 0: no hole): ring region l is covered by the level fill when
    l <= fill, else by ring l when kept; runs of covered regions below k join into one square with a hole."""
    fill, bits = spec
    cov = [(fill if 0 <= fill and l <= fill else (l if bits >> l & 1 else 99)) < k for l in range(5)]
    out, l = [], 0
    while l < 5:
        if cov[l]:
            a = l
            while l + 1 < 5 and cov[l + 1]:
                l += 1
            out.append((int(UNION_H[l]), int(UNION_H[a - 1]) if a > 0 else 0))
        l += 1
    assert len(out) <= 2
    return out


def dropped_levels(fr, Sr, specs):
    """dropped with level sets: separate(fr, Sr, specs), without the boxes whose part in the frame the other
    fixations' smaller boxes cover (_smaller_cover; tested on the grid of the squares' and the part's edges), and with one of
    two identical boxes (the first fixation's)."""
    b = separate(fr, Sr, specs)
    Fn, n = len(fr), len(b)
    if Fn < 2 or n == 0:
        return b
    k = np.searchsorted(SIDES, b.s)
    tab = np.zeros((Fn, 5, 2, 2), dtype=np.int64)                                 # fixation, level, square, (outer, inner)
    for j in range(Fn):
        for kk in range(5):
            for a, oi in enumerate(_smaller_cover(specs[j], kk)):
                tab[j, kk, a] = oi
    ann = tab[:, k].transpose(1, 0, 2, 3).reshape(n, 2 * Fn, 2)                   # (n, A, 2), A = 2 F
    ho, hi = ann[..., 0], ann[..., 1]
    gA = np.repeat(np.arange(Fn), 2)
    ok = (ho > 0) & (b.gid[:, None] != gA[None])                                  # (n, A): a square of another fixation
    cx, cy = np.broadcast_to(fr[gA, 0][None], ho.shape), np.broadcast_to(fr[gA, 1][None], ho.shape)
    z = lambda v: np.where(ok, v, 0)
    ox0, ox1, oy0, oy1 = z(cx - ho), z(cx + ho), z(cy - ho), z(cy + ho)
    ix0, ix1, iy0, iy1 = z(cx - hi), z(cx + hi), z(cy - hi), z(cy + hi)
    rx0, rx1 = np.maximum(b.x0, 0), np.minimum(b.x0 + b.s, Sr)
    ry0, ry1 = np.maximum(b.y0, 0), np.minimum(b.y0 + b.s, Sr)

    def cuts(r0, r1, edges):
        e = np.sort(np.concatenate([r0[:, None], r1[:, None], np.clip(edges, r0[:, None], r1[:, None])], 1), 1)
        return (e[:, 1:] + e[:, :-1]) / 2.0, (e[:, 1:] - e[:, :-1]) > 0             # midpoints, non-empty pieces
    mx, wx = cuts(rx0, rx1, np.concatenate([ox0, ox1, ix0, ix1], 1))
    my, wy = cuts(ry0, ry1, np.concatenate([oy0, oy1, iy0, iy1], 1))
    X, Y = mx[:, :, None, None], my[:, None, :, None]
    e = lambda v: v[:, None, None, :]
    inq = ((X >= e(ox0)) & (X < e(ox1)) & (Y >= e(oy0)) & (Y < e(oy1))
           & ~(e(hi > 0) & (X >= e(ix0)) & (X < e(ix1)) & (Y >= e(iy0)) & (Y < e(iy1))) & e(ok))   # (n, px, py, A)
    covered = (inq.any(-1) | ~(wx[:, :, None] & wy[:, None, :])).all((1, 2))
    b = b.take(~covered)
    _, first = np.unique(b.array(), axis=0, return_index=True)
    return b.take(np.sort(first))


def dropped(fr, Sr, specs=None):
    """separate, without the boxes whose part inside the frame the smaller boxes of the other fixations cover, and with one
    of two identical boxes. The boxes of a fixation smaller than a level-k box cover the square of half-width UNION_H[k - 1]
    around it (its levels tile that square), so a box is covered when its part in the frame lies in the union of those
    squares of the other fixations: tested on the grid of the squares' and the part's edges. With level sets:
    dropped_levels."""
    if specs is not None:
        return dropped_levels(fr, Sr, specs)
    b = separate(fr, Sr)
    Fn, n = len(fr), len(b)
    if Fn < 2 or n == 0:
        return b
    k = np.searchsorted(SIDES, b.s)
    hb = np.where(k > 0, UNION_H[np.maximum(k - 1, 0)], 0)                    # (n,)
    rx0, rx1 = np.maximum(b.x0, 0), np.minimum(b.x0 + b.s, Sr)
    ry0, ry1 = np.maximum(b.y0, 0), np.minimum(b.y0 + b.s, Sr)
    empty = (b.gid[:, None] == np.arange(Fn)[None]) | (hb[:, None] == 0)     # (n, F): no square
    qx0, qx1 = fr[None, :, 0] - hb[:, None], fr[None, :, 0] + hb[:, None]
    qy0, qy1 = fr[None, :, 1] - hb[:, None], fr[None, :, 1] + hb[:, None]
    qx0, qx1 = np.where(empty, 0, qx0), np.where(empty, 0, qx1)
    qy0, qy1 = np.where(empty, 0, qy0), np.where(empty, 0, qy1)

    def cuts(r0, r1, q0, q1):
        e = np.sort(np.concatenate([r0[:, None], r1[:, None], np.clip(q0, r0[:, None], r1[:, None]),
                                    np.clip(q1, r0[:, None], r1[:, None])], 1), 1)
        return (e[:, 1:] + e[:, :-1]) / 2.0, (e[:, 1:] - e[:, :-1]) > 0             # midpoints, non-empty pieces
    mx, wx = cuts(rx0, rx1, qx0, qx1)
    my, wy = cuts(ry0, ry1, qy0, qy1)
    inq = ((mx[:, :, None, None] >= qx0[:, None, None, :]) & (mx[:, :, None, None] < qx1[:, None, None, :])
           & (my[:, None, :, None] >= qy0[:, None, None, :]) & (my[:, None, :, None] < qy1[:, None, None, :])
           & ~empty[:, None, None, :])                                             # (n, pieces x, pieces y, F)
    covered = (inq.any(-1) | ~(wx[:, :, None] & wy[:, None, :])).all((1, 2))
    b = b.take(~covered)
    _, first = np.unique(b.array(), axis=0, return_index=True)
    return b.take(np.sort(first))


def tiling(fr, Sr, ring):
    """The quadtree tiling of the frame for the fixations fr (F, 2), the 96 px ring taking ring (64 or 128) px boxes."""
    h = {128: 384 if ring == 64 else 192, 64: 64, 32: 32}
    n = -(-Sr // 128)
    g = np.arange(n, dtype=np.int64) * 128
    x, y = (a.flatten() for a in np.meshgrid(g, g, indexing="xy"))
    xs, ys, ss = [], [], []
    for s in (128, 64, 32):
        x1, y1 = np.minimum(x + s, Sr), np.minimum(y + s, Sr)
        need = ((x[:, None] < fr[None, :, 0] + h[s]) & (x1[:, None] > fr[None, :, 0] - h[s])
                & (y[:, None] < fr[None, :, 1] + h[s]) & (y1[:, None] > fr[None, :, 1] - h[s])).any(1)
        xs.append(x[~need]); ys.append(y[~need]); ss.append(np.full(int((~need).sum()), s, dtype=np.int64))
        hs = s // 2
        x = (x[need][:, None] + np.array([0, hs, 0, hs])[None]).flatten()
        y = (y[need][:, None] + np.array([0, 0, hs, hs])[None]).flatten()
        keep = (x < Sr) & (y < Sr)
        x, y = x[keep], y[keep]
    xs.append(x); ys.append(y); ss.append(np.full(len(x), 16, dtype=np.int64))
    x0, y0, s = np.concatenate(xs), np.concatenate(ys), np.concatenate(ss)
    z = np.zeros_like(s)
    b = Boxes(x0, y0, s, z, z.copy(), z.copy() - 1)
    return b.take(b.inside(Sr))


def nearest_dist(b, fr):
    """Distance from each box's centre to the nearest fixation (resized px)."""
    cx, cy = b.x0 + b.s / 2.0, b.y0 + b.s / 2.0
    return np.sqrt((cx[:, None] - fr[None, :, 0]) ** 2 + (cy[:, None] - fr[None, :, 1]) ** 2).min(1)


def splittable(b):
    return (b.s % 32 == 0) & (b.s >= 32)


def split(b, idx, Sr):
    """b with the boxes idx split into their four quarters (those that overlap the frame)."""
    if len(idx) == 0:
        return b
    p = b.take(idx)
    hs = p.s // 2
    rep = lambda a: np.repeat(a, 4)
    dx, dy = np.tile([0, 1, 0, 1], len(p)), np.tile([0, 0, 1, 1], len(p))
    ch = Boxes(rep(p.x0) + dx * rep(hs), rep(p.y0) + dy * rep(hs), rep(hs), rep(p.ox), rep(p.oy), rep(p.gid))
    ch = ch.take(ch.inside(Sr))
    keep = np.ones(len(b), dtype=bool)
    keep[idx] = False
    return Boxes.cat([b.take(keep), ch])


def merge_groups(b, Sr):
    """The groups of four siblings that can merge: (parents (g, 6) gid, ox, oy, px, py, side; member index lists)."""
    s2 = 2 * b.s
    ok = s2 <= MAX_SIDE
    if not ok.any():
        return np.zeros((0, 6), dtype=np.int64), []
    px = b.ox + np.floor_divide(b.x0 - b.ox, s2) * s2
    py = b.oy + np.floor_divide(b.y0 - b.oy, s2) * s2
    key = np.stack([b.gid, b.ox, b.oy, px, py, s2], 1)
    ids = np.nonzero(ok)[0]
    uq, inv, cnt = np.unique(key[ids], axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    hs = uq[:, 5] // 2
    q = lambda a: (((a + hs > 0) & (a < Sr)).astype(np.int64) + ((a + 2 * hs > 0) & (a + hs < Sr)).astype(np.int64))
    full = cnt == q(uq[:, 3]) * q(uq[:, 4])                                       # every quarter in the frame is there
    if not full.any():
        return np.zeros((0, 6), dtype=np.int64), []
    order = np.argsort(inv, kind="stable")
    starts = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    members = [ids[order[starts[g]:starts[g] + cnt[g]]] for g in np.nonzero(full)[0]]
    return uq[full], members


def merge(b, parents, members, pick):
    """b with the groups pick (indices into parents) merged into their parents."""
    if len(pick) == 0:
        return b
    keep = np.ones(len(b), dtype=bool)
    for g in pick:
        keep[members[g]] = False
    p = parents[pick]
    return Boxes.cat([b.take(keep), Boxes(p[:, 3].copy(), p[:, 4].copy(), p[:, 5].copy(), p[:, 1].copy(), p[:, 2].copy(),
                                          p[:, 0].copy())])


def split_to_budget(b, fr, Sr, budget):
    """The page's rule: split the boxes, larger first and among one side the nearest to a fixation first, until the next
    split would pass the budget (a split adds 3 tokens, fewer at the frame's edges)."""
    for _ in range(64):
        k = (budget - len(b)) // 3
        cand = np.nonzero(splittable(b))[0]
        if k <= 0 or len(cand) == 0:
            break
        order = np.lexsort((nearest_dist(b.take(cand), fr), -b.s[cand]))
        b = split(b, cand[order[:k]], Sr)
    return b


def random_resize(b, Sr, rng, cap):
    """Random merges of siblings and random splits towards a random target count (module docstring, case random)."""
    n0 = len(b)
    T = int(np.clip(round(n0 * 2.0 ** rng.uniform(-1.0, 1.0)), 8, cap))
    par, mem = merge_groups(b, Sr)
    if len(par):
        m0 = int(rng.integers(0, len(par) // 2 + 1))
        b = merge(b, par, mem, rng.choice(len(par), size=m0, replace=False))
    for _ in range(64):
        n = len(b)
        if n + 3 <= T:
            cand = np.nonzero(splittable(b))[0]
            if len(cand) == 0:
                break
            b = split(b, rng.choice(cand, size=min((T - n) // 3, len(cand)), replace=False), Sr)
        elif n > T:
            par, mem = merge_groups(b, Sr)
            if len(par) == 0:
                break
            b = merge(b, par, mem, rng.choice(len(par), size=min(-(-(n - T) // 3), len(par)), replace=False))
        else:
            break
    return b


def base_boxes(case, fr, Sr, specs=None):
    if case == "single":
        return pattern_boxes(fr[0], 0, Sr) if specs is None else level_boxes(fr[0], 0, Sr, specs[0])
    if case == "separate":
        return separate(fr, Sr, specs)
    if case == "dropped":
        return dropped(fr, Sr, specs)
    if case in ("tile64", "tile128"):
        return tiling(fr, Sr, 64 if case == "tile64" else 128)
    raise ValueError(case)


def make_layout(case, fix, f, rng, scene, cap=CAP, stats=None, levels=None):
    """One glimpse's layout. fix (F, 2) int fixations in scene px (the first is the glimpse's own), f the zoom factor (f > 1
    enlarges), rng a numpy Generator (budget and random draw from it), scene the scene's side in px. stats (a dict): counts
    of glimpses over the cap. levels: a level set per fixation (band, rings), for the cases single, separate and dropped; None:
    whole patterns."""
    assert case in CASES, case
    assert levels is None or (case in PATTERN_CASES and len(levels) >= (1 if case == "single" else len(fix))), (case, levels)
    Sr = resized_side(f, scene)
    fix = np.asarray(fix, dtype=np.int64).reshape(-1, 2)
    fr = (fix * Sr) // scene                                                        # as fovea.Fovea.zoomed
    base = ""
    if levels is not None:
        b = base_boxes(case, fr, Sr, levels)
    elif case == "budget":
        base = ("tile64", "tile128", "dropped", "separate")[int(rng.integers(4))]
        budget = min(cap, int(round(rng.uniform(1.0, 2.0) * len(separate(fr, Sr)))))
        b = split_to_budget(base_boxes(base, fr, Sr), fr, Sr, budget)
    elif case == "random":
        base = ("single", "separate", "dropped", "tile64", "tile128")[int(rng.integers(5))]
        b = random_resize(base_boxes(base, fr, Sr), Sr, rng, cap)
    else:
        b = base_boxes(case, fr, Sr)
    if len(b) > cap:                                                                 # the cap: merges, then the farthest
        if stats is not None:
            stats["capped"] = stats.get("capped", 0) + 1
        for _ in range(64):
            par, mem = merge_groups(b, Sr)
            if len(b) <= cap or len(par) == 0:
                break
            b = merge(b, par, mem, rng.choice(len(par), size=min(-(-(len(b) - cap) // 3), len(par)), replace=False))
        if len(b) > cap:
            b = b.take(np.sort(np.argsort(nearest_dist(b, fr), kind="stable")[:cap]))
    return Layout(b.array(), fr, Sr, float(f), case, base, None if levels is None else list(levels))


class Sampler:
    """Draws the token sets of training glimpses: per glimpse (shared by the batch, so the scenes' token counts are alike) a
    case with probabilities probs, a count of fixations (NFIX_MULTI for separate and dropped, NFIX_ANY for the others, 1 for
    single) and a zoom (1 with probability zoom1, else 2^(k/4) for k uniform in ZOOM_K); per scene the extra fixations,
    uniform in the frame. The first fixation is the one the trainer's plan gives. levels: the probabilities of
    LEVEL_KINDS, a level set per fixation and scene in the cases single, separate and dropped, and with probability q a
    glimpse is the ordinary one, so that ordinary glimpses are a share plain of all (module docstring); None: whole patterns."""

    def __init__(self, seed, scene, probs=PROBS, zoom1=0.5, cap=CAP, levels=None, plain=0.15):
        assert len(probs) == len(CASES) and abs(sum(probs) - 1) < 1e-6, probs
        self.rng, self.p, self.zoom1, self.cap = np.random.default_rng(seed), np.asarray(probs, dtype=float), zoom1, cap
        self.scene = int(scene)
        self.stats = {"glances": 0, "tokens": 0, "max": 0, "capped": 0}
        self.levels = None
        if levels is not None:
            assert len(levels) == len(LEVEL_KINDS) and abs(sum(levels) - 1) < 1e-6, levels
            self.levels = np.asarray(levels, dtype=float)
            p0 = self.p[CASES.index("single")] * zoom1 * self.levels[0]               # ordinary glimpses without q
            self.q = max(0.0, (plain - p0) / (1 - p0))
            self.stats["plain"] = 0

    def level_set(self, fr, Sr):
        """One fixation's level set (fr: the fixation in the resized frame, Sr its side)."""
        r = self.rng
        kind = LEVEL_KINDS[int(r.choice(len(LEVEL_KINDS), p=self.levels))]
        if kind == "full":
            return FULL
        if kind == "outer":
            return band(0, int(r.integers(0, 4)))
        if kind == "fine":
            return band(int(r.integers(1, 5)), 4)
        if kind == "both":
            return band(*BOTH[int(r.integers(len(BOTH)))])
        seen = 0                                                                     # rings with a box in the frame
        for l in np.unique(np.searchsorted(SIDES, pattern_boxes(fr, 0, Sr).s)):
            seen |= 1 << int(l)
        ok = [b for b in RING_SETS if b & seen]
        pick = ok[int(r.integers(len(ok)))]
        return rings([l for l in range(5) if pick >> l & 1])

    def spec(self):
        r = self.rng
        case = CASES[int(r.choice(len(CASES), p=self.p))]
        nf = NFIX_MULTI if case in ("separate", "dropped") else NFIX_ANY
        F_ = 1 if case == "single" else int(r.choice(list(nf), p=list(nf.values())))
        f = 1.0 if r.random() < self.zoom1 else 2.0 ** (int(r.choice(ZOOM_K)) / 4)
        return case, F_, f

    def draw(self, fix):
        """fix (B, 2) the scenes' first fixations, scene px (numpy or a tensor) -> B layouts."""
        fix = np.asarray(fix.cpu() if torch.is_tensor(fix) else fix, dtype=np.int64)[:, :2]
        plain = self.levels is not None and self.rng.random() < self.q              # the ordinary glimpse
        case, F_, f = ("single", 1, 1.0) if plain else self.spec()
        out = []
        for b in range(fix.shape[0]):
            fx = np.concatenate([fix[b:b + 1], self.rng.integers(0, self.scene, (F_ - 1, 2))], 0)
            lv = None
            if self.levels is not None:
                if case in PATTERN_CASES and not plain:
                    Sr = resized_side(f, self.scene)
                    lv = [self.level_set(p, Sr) for p in (fx * Sr) // self.scene]
                if case == "single" and f == 1.0 and (lv is None or lv[0] == FULL):
                    self.stats["plain"] += 1
            L = make_layout(case, fx, f, self.rng, self.scene, self.cap, self.stats, levels=lv)
            out.append(L)
            self.stats["glances"] += 1; self.stats["tokens"] += len(L); self.stats["max"] = max(self.stats["max"], len(L))
        return out

    def summary(self, reset=True):
        s = self.stats
        out = f"tokens mean {s['tokens'] / max(1, s['glances']):.0f} max {s['max']}" + (f" capped {s['capped']}" if s["capped"] else "")
        if self.levels is not None:
            out += f" ordinary {s['plain'] / max(1, s['glances']):.2f}"
        if reset:
            self.stats = {"glances": 0, "tokens": 0, "max": 0, "capped": s["capped"], **({"plain": 0} if self.levels is not None else {})}
        return out


# ------------------------------------------------------------------------------------------------ tokens and geometry
def resized(scene, Sr):
    """(3, S, S) uint8 -> (3, Sr, Sr) uint8, as fovea.resize_scene resizes a zoomed scene."""
    S = scene.shape[-1]
    if Sr == S:
        return scene
    mode = dict(mode="area") if Sr < S else dict(mode="bicubic", align_corners=False)
    return F.interpolate(scene[None].float(), size=(Sr, Sr), **mode).round().clamp(0, 255).to(scene.dtype)[0]


_AR17 = {}


def box_tokens(img, boxes):
    """img (3, Sr, Sr) uint8 on the device, boxes (n, 3) int64 numpy -> (n, 3, 16, 16) uint8: each token pixel the floor of
    the mean of its side/16 square of pixels, 0 outside the image (Fovea.tokens' integral-image rule)."""
    dev = img.device
    Sr = img.shape[-1]
    x0, y0, s = boxes[:, 0], boxes[:, 1], boxes[:, 2]
    lx, ly = int(x0.min()), int(y0.min())
    hx, hy = int((x0 + s).max()), int((y0 + s).max())
    W, H = hx - lx, hy - ly
    win = img.new_zeros(3, H, W)
    sx0, sy0, sx1, sy1 = max(lx, 0), max(ly, 0), min(hx, Sr), min(hy, Sr)
    if sx1 > sx0 and sy1 > sy0:
        win[:, sy0 - ly:sy1 - ly, sx0 - lx:sx1 - lx] = img[:, sy0:sy1, sx0:sx1]
    dt = torch.int32 if (H + 1) * (W + 1) * 255 < 2 ** 31 - 1 else torch.int64
    ii = F.pad(win, (1, 0, 1, 0)).cumsum(-1, dtype=dt).cumsum(-2, dtype=dt).flatten(1)          # (3, (H+1)(W+1))
    if dev not in _AR17:
        _AR17[dev] = torch.arange(17, device=dev)
    ar = _AR17[dev]
    bt = torch.from_numpy(boxes).to(dev)
    st = bt[:, 2] // 16
    xs = (bt[:, 0] - lx)[:, None] + st[:, None] * ar[None]                         # (n, 17)
    ys = (bt[:, 1] - ly)[:, None] + st[:, None] * ar[None]
    W1 = W + 1
    idx = lambda r, c: (r[:, :, None] * W1 + c[:, None, :]).flatten()
    a, b_, c, d = (ii[:, idx(r, cc)] for r, cc in ((ys[:, 1:], xs[:, 1:]), (ys[:, 1:], xs[:, :-1]),
                                                  (ys[:, :-1], xs[:, 1:]), (ys[:, :-1], xs[:, :-1])))
    n = len(boxes)
    t = (a - b_ - c + d).view(3, n, 16, 16).floor_divide((st * st).to(dt).view(1, n, 1, 1)).to(torch.uint8)
    return t.permute(1, 0, 2, 3)


def level_of(side):
    """The pattern level nearest in log2 to each side (resized px)."""
    return np.abs(np.log2(np.asarray(side, dtype=np.float64))[:, None] - np.log2(SIDES)[None]).argmin(1)


def tokens(scenes, layouts):
    """tokens_reference's outputs, bit for bit, made for the whole batch at once and without a wait for the device: the
    layouts' numbers go up in one copy from pinned memory, and each token pixel is read from the integral image of the
    (resized) scene with its square's edges clamped to the frame, which sums what the zero-filled window of box_tokens sums."""
    dev = scenes.device
    S = scenes.shape[-1]
    B = len(layouts)
    ns = [len(L) for L in layouts]
    assert min(ns) > 0, f"an empty layout ({layouts[ns.index(0)].case})"
    M = max(ns)
    box = np.empty((B, M, 4), np.int64)                                              # x0, y0, side, level
    per = np.empty((B, 4), np.int64)                                                 # count, Sr, first fixation (x, y)
    for b, L in enumerate(layouts):
        n = ns[b]
        box[b, :n, :3] = L.boxes[:, :3]
        box[b, n:, :3] = L.boxes[:1, :3]                                             # padding repeats the first box
        box[b, :, 3] = level_of(box[b, :, 2])
        per[b] = (n, L.Sr, L.fr[0][0], L.fr[0][1])
    up = torch.from_numpy(np.concatenate([box.reshape(-1), per.reshape(-1)])).pin_memory().to(dev, non_blocking=True)
    bt, pr = up[:B * M * 4].view(B, M, 4), up[B * M * 4:].view(B, 4)
    x0, y0, s, level = bt.unbind(-1)
    valid = torch.arange(M, device=dev)[None] < pr[:, :1]
    tok = torch.empty(B, M, 3, 16, 16, dtype=torch.uint8, device=dev)
    if dev not in _AR17:
        _AR17[dev] = torch.arange(17, device=dev)
    ar = _AR17[dev]
    srs = [L.Sr for L in layouts]
    for Sr in sorted(set(srs)):                                                      # one zoom a glimpse: one group
        sel = [b for b in range(B) if srs[b] == Sr]
        whole = len(sel) == B
        ix = None if whole else torch.tensor(sel).pin_memory().to(dev, non_blocking=True)
        img = scenes if whole else scenes.index_select(0, ix)
        if Sr != S:
            mode = dict(mode="area") if Sr < S else dict(mode="bicubic", align_corners=False)
            img = F.interpolate(img.float(), size=(Sr, Sr), **mode).round().clamp(0, 255).to(scenes.dtype)
        dt = torch.int32 if (Sr + 1) * (Sr + 1) * 255 < 2 ** 31 - 1 else torch.int64
        ii = F.pad(img, (1, 0, 1, 0)).cumsum(-1, dtype=dt).cumsum(-2, dtype=dt).flatten(2)   # (b, 3, (Sr+1)^2)
        gx0, gy0, gs = (x0, y0, s) if whole else (x0[ix], y0[ix], s[ix])
        st = gs // 16
        xs = (gx0[..., None] + st[..., None] * ar).clamp(0, Sr)                     # (b, M, 17) the squares' edges
        ys = (gy0[..., None] + st[..., None] * ar).clamp(0, Sr)
        W1 = Sr + 1
        nb = ii.shape[0]

        def at(r, c):
            k = (r[:, :, :, None] * W1 + c[:, :, None, :]).view(nb, 1, -1).expand(nb, 3, -1)
            return ii.gather(2, k)

        t = at(ys[..., 1:], xs[..., 1:]) - at(ys[..., 1:], xs[..., :-1]) - at(ys[..., :-1], xs[..., 1:]) + at(ys[..., :-1], xs[..., :-1])
        t = t.view(nb, 3, M, 16, 16).floor_divide((st * st).to(dt).view(nb, 1, M, 1, 1)).to(torch.uint8).permute(0, 2, 1, 3, 4)
        if whole:
            tok.copy_(t)
        else:
            tok.index_copy_(0, ix, t)
    tok.mul_(valid[:, :, None, None, None])                                          # padding: zeros, as tokens_reference
    if all(Sr == S for Sr in srs):                                                   # as Fovea without a zoom: exact centres
        ctr = torch.stack([x0 + s // 2, y0 + s // 2], -1).float()
        size = s.float()
    else:                                                                            # as Fovea.boxes with a zoom
        ze = (S / pr[:, 1].float())[:, None]
        ctr = torch.stack([x0.float() * ze, y0.float() * ze], -1) + (s.float() * ze)[..., None] / 2
        size = s.float() * ze
    pos = torch.stack([ctr[..., 1], ctr[..., 0]], -1) / S * 2 - 1
    rel = torch.stack([x0 + s // 2 - pr[:, None, 2], y0 + s // 2 - pr[:, None, 3]], -1).float()
    g = {"valid": valid, "pos": pos, "ctr": ctr, "size": size, "level": level}
    return tok, g, rel, size


def tokens_reference(scenes, layouts):
    """scenes (B, 3, S, S) uint8 on the device, one Layout per scene -> tok (B, M, 3, 16, 16) uint8 (M the batch's largest
    count; the shorter glimpses padded with masked tokens), g (the canvas geometry: valid, pos, ctr, size, level), rel (B, M, 2)
    float, each box's centre (x, y) relative to the glimpse's first fixation in the resized frame's px, for the encoder's
    positions (encoder.py, "Token sets"), and size (B, M) the sides in scene px. Padding repeats a scene's first box (finite
    values), masked."""
    dev = scenes.device
    S = scenes.shape[-1]
    B = len(layouts)
    M = max(1, max(len(L) for L in layouts))
    tok = torch.zeros(B, M, 3, 16, 16, dtype=torch.uint8, device=dev)
    rows = []
    for b, L in enumerate(layouts):
        n = len(L)
        assert n > 0, f"an empty layout ({L.case})"
        tok[b, :n] = box_tokens(resized(scenes[b], L.Sr), L.boxes)
        bx = np.concatenate([L.boxes, np.repeat(L.boxes[:1], M - n, 0)], 0)
        rows.append((bx, n, L))
    x0 = torch.from_numpy(np.stack([r[0][:, 0] for r in rows])).to(dev)
    y0 = torch.from_numpy(np.stack([r[0][:, 1] for r in rows])).to(dev)
    s = torch.from_numpy(np.stack([r[0][:, 2] for r in rows])).to(dev)
    Sr = torch.tensor([r[2].Sr for r in rows], device=dev)
    native = bool((Sr == S).all())
    if native:                                                                       # as Fovea without a zoom: exact centres
        ctr = torch.stack([x0 + s // 2, y0 + s // 2], -1).float()
        size = s.float()
    else:                                                                            # as Fovea.boxes with a zoom
        ze = (S / Sr.float())[:, None]
        ctr = torch.stack([x0.float() * ze, y0.float() * ze], -1) + (s.float() * ze)[..., None] / 2
        size = s.float() * ze
    pos = torch.stack([ctr[..., 1], ctr[..., 0]], -1) / S * 2 - 1
    valid = torch.arange(M, device=dev)[None] < torch.tensor([r[1] for r in rows], device=dev)[:, None]
    level = torch.from_numpy(np.stack([level_of(r[0][:, 2]) for r in rows])).to(dev)
    f0 = torch.from_numpy(np.stack([r[2].fr[0] for r in rows])).to(dev)              # (B, 2) the first fixation, resized px
    rel = torch.stack([x0 + s // 2 - f0[:, None, 0], y0 + s // 2 - f0[:, None, 1]], -1).float()
    g = {"valid": valid, "pos": pos, "ctr": ctr, "size": size, "level": level}
    return tok, g, rel, size


# ------------------------------------------------------------------------------------------------ test configurations
TEST_CONFIGS = [("single", 1, f) for f in (0.5, 1.0, 2.0)] + \
               [(c, n, f) for c in CASES[1:] for n in (2, 4) for f in (0.5, 1.0, 2.0)]


def config_name(case, n, f):
    return f"{case}_n{n}_f{f:g}"


# the test set 'levels': each scene has 4 places (a seeded generator); every
# band at zoom 1 for one glimpse from the start canvas (at place 0), and sequences of 4 glimpses, (level set, place) each:
LEVEL_BANDS = [(lo, hi) for lo in range(5) for hi in range(lo, 5)]
LEVEL_SEQS = {
    "a": [(FULL, 0)] + [(band(0, 1), i) for i in (1, 2, 3)],     # the whole pattern, then band [0, 1] at new places
    "b": [(FULL, 0)] + [(band(0, 0), i) for i in (1, 2, 3)],     # the whole pattern, then band [0, 0]
    "c": [(band(1, 4), i) for i in range(4)],                     # band [1, 4] (16 px replaced by 32 px) every glimpse
    "d": [(band(4, 4), 0)] + [(band(0, 2), i) for i in (1, 2, 3)],   # the coarse grid only, then band [0, 2]
    "e": [(FULL, 0), (rings((1, 2, 3, 4)), 0), (FULL, 2), (FULL, 3)],  # rings 1 to 4 only at place 0 again, then elsewhere
    "full": [(FULL, i) for i in range(4)],                        # for comparison: the whole pattern at the same places
}
# the token sets of validation with --tile: 2 glimpses, one configuration per case
VAL_TILE = [("single", 1, 2.0), ("separate", 2, 1.0), ("dropped", 4, 1.0), ("tile64", 2, 1.0), ("tile128", 4, 0.5),
            ("budget", 2, 1.0), ("random", 3, 2.0)]
VAL_LEVEL_BANDS = [(0, 1), (0, 3), (1, 4), (2, 4), (4, 4)]          # the level sets of validation with --tile-levels
VAL_LEVEL_SEQS = {k: LEVEL_SEQS[k] for k in ("a", "d", "e", "full")}
