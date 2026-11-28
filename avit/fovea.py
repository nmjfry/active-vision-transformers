"""The scene, the foveated glimpse and the canvas grid.

Glimpse     172 boxes around a fixation, in five levels (Segment This Thing's foveation pattern, Schmidt and Newcombe, CVPR 2025,
         written out here so that the repository does not need STT's code). From the centre out the levels are grids of 4, 4,
         6, 8 and 10 boxes per side, with strides 1, 2, 4, 6 and 8: each box is reduced to a 16 x 16 px token by averaging
         stride x stride blocks (integer division, as STT's Foveator), so the boxes are 16, 32, 64, 96 and 128 px of the scene.
         The 16 boxes of the first level cover the central 64 px at full resolution, and the outermost level reaches a field of
         FIELD = 1280 px. Each level after the first is the ring of its grid outside the level before it. Pixels outside the
         scene are 0; a box is valid if any part of it lies in the scene, and the boxes outside the scene are skipped (not
         computed, and masked everywhere).
Positions are (row, col) in [-1, 1] over the scene (CanViT's convention); fixations are (x, y) in scene px.

Frames (Frame, FRAMES). The scene is a square of SA-V's frames (16:9, a 720 px short side) at native resolution:
  "crop512"  the frame's 720 px square cut to a 512 px square (at a random place in training, else 96 px in from the left and
             top: on the 16 px cell grid, 6 cells in); the canvas is 32 x 32 cells of 16 px, one per DINOv3 patch of the crop
             at 512 px. The paper's default frame.
  "720"      the frame's 720 px square as it is; the canvas is 45 x 45 cells of 16 px, one per DINOv3 patch of the scene at
             720 px.
  "1280"     the first model's frame: a 1280 px square, with a 32 x 32 canvas of 40 px cells, one per DINOv3 patch of the scene
             seen at 512 px. The module constants (SCENE, GRID, CELL) keep this frame's values; code that depends on the frame
             takes a Frame.
The glimpse is the same 172 boxes in every frame, so more of its outer boxes fall outside a smaller scene.

Zoom, as the paper defines it: at zoom z a box of the pattern has side s / z and its centre is at fixation + (centre -
fixation) / z, so z > 1 gives finer tokens over a smaller field and z < 1 coarser tokens over a wider one. It is computed by
resizing the scene: a glimpse at zoom z sees the scene resized to side = floor(S z) px (zoom_side; z = 2 doubles the scene's
side, z = 0.5 halves it), by area averages to reduce and a bicubic filter to enlarge (rounded to uint8; resize_scene), with the
fixation moved to floor(fixation x side / S) in the resized scene. The pattern is laid out in the resized scene unchanged, so
each box covers about 1 / z times its native side of the scene. A box is valid if it meets the resized scene. The boxes, centres, positions and box sides the canvas model sees
are the resized scene's, scaled back to scene px by S / side (float). The methods below take side, the resized scene's side in
px; None or side = S is the native glimpse, computed exactly as without a zoom.
In training (train_canvas.py --zoom-in-out), side may also be a (B,) tensor, one side
per scene of the batch. Such a glimpse takes the zoom path for every scene, including those at side = S (at
side = S the zoom path gives the native glimpse's tokens, validity, positions and box sides). Each scene is resized to its own
side and put at the top left of an empty square as large as the largest side.

Filled centre (fill=True; loading only): the 16 px boxes are dropped (kept in the pattern so
that every other box keeps its index, but never valid) and four 32 px boxes are appended, their top-left corners at
(-32, -32), (0, -32), (-32, 0) and (0, 0) px from the fixation: 176 boxes, 160 valid.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

SCENE = 1280                          # scene side, px
TOKEN = 16                            # token side, token px
STRIDES = [1, 2, 4, 6, 8]             # per foveation level, finest first
GRIDS = [4, 4, 6, 8, 10]              # tokens per side of each level's square
FIELD = TOKEN * STRIDES[-1] * GRIDS[-1]   # 1280: the side of the field a glimpse covers
HALF = FIELD // 2
GRID = 32                             # canvas cells per side
CELL = SCENE // GRID                  # 40 px
FILL_DXY = ((-32, -32), (0, -32), (-32, 0), (0, 0))   # the filled centre: corners of its four 32 px tokens from the fixation
CROP_FROM, CROP_OFF = 720, 96         # the native crop: the frame's square at 720 px; away from training, the crop 96 px in


@dataclass(frozen=True)
class Frame:
    """The scene and the canvas (module docstring, "Frames"). scene: the scene's side in px; grid: canvas cells per side, one
    per DINOv3 patch of the teacher's input, whose side is 16 x grid px; crop: 0, or the side of the native crop cut from the
    frame's square at CROP_FROM px (the scene is then the crop)."""
    name: str
    scene: int
    grid: int
    crop: int = 0

    @property
    def teach_px(self):
        return 16 * self.grid

    @property
    def cell(self):
        return self.scene // self.grid


FRAMES = {"1280": Frame("1280", SCENE, GRID), "720": Frame("720", 720, 45), "crop512": Frame("crop512", 512, 32, crop=512)}


def frame_of(args):
    """The frame of a run, from its args (scene, canvas_grid, crop)."""
    args = args or {}
    want = (int(args.get("scene") or SCENE), int(args.get("canvas_grid") or GRID), int(args.get("crop") or 0))
    for f in FRAMES.values():
        if (f.scene, f.grid, f.crop) == want:
            return f
    raise SystemExit(f"no frame here has scene {want[0]} px, a {want[1]} x {want[1]} canvas and crop {want[2]}")


def foveation_pattern(token=TOKEN, strides=STRIDES, grids=GRIDS, fill=False):
    """The tokens of one glimpse: (N, 2) x, y of each token's top-left corner in the field (px, the field's top-left is 0)
    and (N,) its stride. Level 0 is a full grid; each later level is the ring of its grid outside the previous level's
    square. Order: level by level, row-major within a level (STT's Foveator.token_corner_indices and token_strides). fill:
    the filled centre's four tokens appended."""
    blocks = [s * g for s, g in zip(strides, grids)]
    corners, strides_out = [], []
    for i, (s, g, b) in enumerate(zip(strides, grids, blocks)):
        xy = torch.stack(torch.meshgrid(torch.arange(g), torch.arange(g), indexing="xy"), -1)    # (g, g, 2): [row, col] = (col, row)
        if i == 0:
            c = xy.flatten(0, 1)
        else:
            inner = blocks[i - 1] // s
            r = (g - inner) // 2                           # the ring's thickness in tokens
            assert inner * s == blocks[i - 1] and 2 * r + inner == g, "the levels must nest evenly"
            parts = [xy[:r].flatten(0, 1)]
            for row in xy[r:-r]:
                parts += [row[:r], row[-r:]]
            parts.append(xy[-r:].flatten(0, 1))
            c = torch.cat(parts)
        corners.append((blocks[-1] - b) // 2 + s * c)
        strides_out.append(torch.full((len(c),), s))
    corner, stride = token * torch.cat(corners), torch.cat(strides_out)
    if fill:
        half = token * strides[-1] * grids[-1] // 2
        corner = torch.cat([corner, torch.tensor([[half + dx, half + dy] for dx, dy in FILL_DXY], dtype=corner.dtype)])
        stride = torch.cat([stride, torch.full((len(FILL_DXY),), 2, dtype=stride.dtype)])
    return corner, stride


class Fovea:
    """The glimpse's tokens and their geometry, for a batch, on the GPU. fill: the filled centre (module docstring); frame:
    the scene and canvas (default FRAMES["1280"])."""

    def __init__(self, device, fill=False, frame=None):
        corner, stride = foveation_pattern(fill=fill)
        self.fill = fill
        self.frame = frame or FRAMES["1280"]
        self.N = len(stride)                                               # 172; 176 with the filled centre
        self.corner = corner.long().to(device)                            # (N, 2) x, y of each token's corner in the field
        self.stride = stride.long().to(device)                            # (N,)
        self.size = TOKEN * self.stride                                   # token side, scene px
        self.level = torch.tensor([STRIDES.index(int(s)) for s in stride], device=device)    # (N,) 0 finest .. 4
        self.keep = (self.level != 0) if fill else torch.ones(self.N, dtype=torch.bool, device=device)   # fill: no 16 px tokens
        g = torch.stack(torch.meshgrid(torch.arange(TOKEN), torch.arange(TOKEN), indexing="xy"), -1).to(device)
        lo = self.corner.view(-1, 1, 1, 2) + self.stride.view(-1, 1, 1, 1) * g.view(1, TOKEN, TOKEN, 2)   # (N, 16, 16, 2)
        hi = lo + self.stride.view(-1, 1, 1, 1)
        W1 = FIELD + 1
        self.idx = [(a[..., 1] * W1 + b[..., 0]).flatten() for a, b in ((hi, hi), (hi, lo), (lo, hi), (lo, lo))]
        self.lo, self.hi = lo, hi                                         # (N, 16, 16, 2) each token pixel's block in the field
        self.div = self.stride.square().view(1, 1, -1, 1, 1).int()
        self._host = None                                                 # CPU copies of the tables (valid_host)

    def native(self, side):
        """Whether side (the resized scene's side in px, or None) is the native glimpse (module docstring, "Zoom"). A (B,)
        tensor of sides, one per scene ("Zoom in training"), is never native: every scene takes the zoom path."""
        if per_scene(side):
            return False
        return side is None or int(side) == self.frame.scene

    def zoomed(self, fix, side):
        """The glimpse at zoom (module docstring, "Zoom"): fix (B, 2) long in scene px -> the fixation (B, 2) in the scene
        resized to side px, and ze (B,) float32, the scene px of one px of the resized scene (S / side). side: one side, or
        a (B,) tensor of sides, one per scene."""
        if per_scene(side):
            sb = on_device(side.long(), fix.device)
        else:
            sb = torch.full((fix.shape[0],), int(side), dtype=torch.long, device=fix.device)
        return torch.div(fix * sb[:, None], self.frame.scene, rounding_mode="floor"), self.frame.scene / sb.float()

    def tokens(self, scenes: torch.Tensor, fix: torch.Tensor, side=None):
        """scenes (B, 3, S, S) uint8 on the device, fix (B, 2) long x, y in scene px -> tokens (B, N, 3, 16, 16) uint8 and
        valid (B, N) bool. Each token pixel is the mean of a stride x stride block (from an integral image of the field).
        side: the glimpse at zoom, on the scene resized to side px (module docstring, "Zoom"); None: native."""
        B = scenes.shape[0]
        if per_scene(side):                                                # a side per scene (module docstring, "Zoom in
            sb = side.long().tolist()                                      # training"): each scene resized to its own side,
            side = on_device(side, fix.device)                             # at the top left of an empty square (sides given
            valid = self.valid(fix, side)                                  # on the CPU are read there)
            M = max(self.frame.scene, max(sb))
            big = scenes.new_zeros(B, scenes.shape[1], M, M)
            for b in range(B):
                big[b, :, :sb[b], :sb[b]] = resize_scene(scenes[b:b + 1], sb[b])[0]
            t, _ = Fovea.tokens(self, big, self.zoomed(fix, side)[0])     # (its validity in the frame is not used)
            return t, valid
        if not self.native(side):                                          # the zoom: the pattern in the resized scene
            valid = self.valid(fix, side)
            scenes, fix = resize_scene(scenes, int(side)), self.zoomed(fix, side)[0]
            t, _ = Fovea.tokens(self, scenes, fix)                         # (its validity in the frame is not used)
            return t, valid
        # Each token pixel is the sum of its block of the scene, from the scene's own integral image: the pixels outside the scene
        # are 0, so a block's sum is that of its part inside the scene, read at its corners clamped to the scene. The same sums as
        # an integral image of the field around the fixation, without cutting that field out per scene (which read each
        # fixation back from the device) or summing its 1,280 x 1,280 px for every glimpse.
        H, W = scenes.shape[-2:]
        ii = torch.nn.functional.pad(scenes, (1, 0, 1, 0)).cumsum(-1, dtype=torch.int32).cumsum(-2, dtype=torch.int32).flatten(2)
        off = (fix - HALF)[:, None, None, None, :]                         # the field's corner in scene px, (B, 1, 1, 1, 2)
        lo, hi = self.lo[None] + off, self.hi[None] + off                  # (B, N, 16, 16, 2)
        x0, x1 = lo[..., 0].clamp(0, W), hi[..., 0].clamp(0, W)
        y0, y1 = lo[..., 1].clamp(0, H), hi[..., 1].clamp(0, H)
        at = lambda y, x: ii.gather(2, (y * (W + 1) + x).view(B, 1, -1).expand(B, ii.shape[1], -1))  # noqa: E731
        s = at(y1, x1) - at(y1, x0) - at(y0, x1) + at(y0, x0)
        t = (s.view(B, 3, self.N, TOKEN, TOKEN).floor_divide(self.div)).to(torch.uint8)
        return t.permute(0, 2, 1, 3, 4).contiguous(), self.valid(fix)

    def valid_host(self, fix, side=None):
        """valid for fix (B, 2) and side (None, one side, or a (B,) tensor of sides) on the CPU, computed there from CPU copies of
        the tables, so that the number of valid tokens is known without reading the device."""
        if self._host is None or self._host[0] != self.frame:
            self._host = (self.frame, self.corner.cpu(), self.size.cpu(), self.keep.cpu())
        _, corner, size, keep = self._host
        if self.native(side):
            fr, lim = fix, self.frame.scene
        else:
            sb = side.long() if per_scene(side) else torch.full((fix.shape[0],), int(side), dtype=torch.long)
            fr, lim = torch.div(fix * sb[:, None], self.frame.scene, rounding_mode="floor"), sb[:, None, None]
        x0 = fr[:, None, :] - HALF + corner[None]
        x1 = x0 + size[None, :, None]
        ov = (torch.minimum(x1, torch.as_tensor(lim)) - x0.clamp(min=0)).clamp(min=0)
        return ((ov[..., 0] * ov[..., 1]) > 0) & keep

    def boxes(self, fix, side=None):
        """(B, N, 2) x, y of each token's box corner and (B, N, 2) its far corner, in scene px. side: at zoom, the resized
        scene's boxes scaled back to the scene (float; module docstring, "Zoom")."""
        if not self.native(side):
            fr, ze = self.zoomed(fix, side)
            x0 = (fr[:, None, :] - HALF + self.corner[None]).float() * ze[:, None, None]
            return x0, x0 + self.sides(fix, side)[..., None]
        x0 = fix[:, None, :] - HALF + self.corner[None]
        return x0, x0 + self.size[None, :, None]

    def sides(self, fix, side=None):
        """(B, N) float: each token's box side in scene px (16 x stride; at zoom, times S / side)."""
        if not self.native(side):
            return self.size.float()[None] * self.zoomed(fix, side)[1][:, None]
        return self.size.float()[None].expand(fix.shape[0], -1)

    def valid(self, fix, side=None):
        """(B, N) bool: the token's box overlaps the scene (and, with the filled centre, it is not a 16 px token). side: at
        zoom, the box in the resized scene overlaps the resized scene."""
        if not self.native(side):
            fr, _ = self.zoomed(fix, side)
            x0 = fr[:, None, :] - HALF + self.corner[None]
            x1 = x0 + self.size[None, :, None]
            if per_scene(side):                                            # each scene's own side
                lim = on_device(side.long(), fix.device)[:, None, None]
                ov = (torch.minimum(x1, lim) - x0.clamp(min=0)).clamp(min=0)
            else:
                ov = (x1.clamp(max=int(side)) - x0.clamp(min=0)).clamp(min=0)
            return ((ov[..., 0] * ov[..., 1]) > 0) & self.keep
        x0, x1 = self.boxes(fix)
        ov = (x1.clamp(max=self.frame.scene) - x0.clamp(min=0)).clamp(min=0)
        return ((ov[..., 0] * ov[..., 1]) > 0) & self.keep

    def centres(self, fix, side=None):
        """(B, N, 2) x, y token centres in scene px (at zoom: of the boxes scaled back to the scene)."""
        if not self.native(side):
            x0, _ = self.boxes(fix, side)
            return x0 + self.sides(fix, side)[..., None] / 2
        return (fix[:, None, :] - HALF + self.corner[None] + self.size[None, :, None] // 2).float()

    def positions(self, fix, side=None):
        """(B, N, 2) (row, col) in [-1, 1] over the scene."""
        c = self.centres(fix, side)
        return torch.stack([c[..., 1], c[..., 0]], -1) / self.frame.scene * 2 - 1

    def cell_level(self, fix, side=None):
        """(B, G*G) the level (0 finest .. 4) of the token whose box holds each cell's centre; 5 where no token does."""
        cc = cell_centres_px(fix.device, self.frame)
        x0, x1 = self.boxes(fix, side)
        inside = ((cc[None, :, None, :] >= x0[:, None]) & (cc[None, :, None, :] < x1[:, None])).all(-1)   # (B, G*G, N)
        lv = torch.where(inside, self.level.view(1, 1, -1), torch.full_like(self.level.view(1, 1, -1), 5))
        return lv.min(-1).values


def cell_centres_px(device, frame=None):
    """(G*G, 2) x, y centres of the canvas cells in scene px, row-major."""
    frame = frame or FRAMES["1280"]
    c = (torch.arange(frame.grid, device=device).float() + 0.5) * frame.cell
    yy, xx = torch.meshgrid(c, c, indexing="ij")
    return torch.stack([xx.flatten(), yy.flatten()], -1)


def cell_positions(device="cpu", grid=GRID):
    """(G*G, 2) (row, col) in [-1, 1] of the canvas cells' centres, row-major."""
    c = (torch.arange(grid, device=device, dtype=torch.float32) + 0.5) / grid * 2 - 1
    return torch.stack(torch.meshgrid(c, c, indexing="ij"), dim=-1).flatten(0, 1)


def geometry(fov: Fovea, fix, side=None):
    """What the canvas model needs to know about a glimpse: which tokens are valid, where they are, and their box sides (px,
    for the size term). side: the glimpse at zoom (module docstring, "Zoom")."""
    gl = glimpse_positions(fov, fix.shape[0])            # for the token block in the glimpse's own frame (canvas.Cfg.tb_glimpse)
    if not fov.native(side):
        return {"valid": fov.valid(fix, side), "pos": fov.positions(fix, side), "size": fov.sides(fix, side), "pos_gl": gl}
    return {"valid": fov.valid(fix), "pos": fov.positions(fix), "size": fov.size.float()[None].expand(fix.shape[0], -1), "pos_gl": gl}


def glimpse_positions(fov: Fovea, B):
    """(B, N, 2) each token's place in its glimpse's own frame: (row, col) of its box centre from the fixation, in the pattern's
    px, / (scene / 2), the units of "pos". The same at every zoom."""
    off = fov.corner.float() + fov.size.float()[:, None] / 2 - HALF
    return (torch.stack([off[:, 1], off[:, 0]], -1) / (fov.frame.scene / 2))[None].expand(B, -1, -1)


def on_device(v, device):
    """v on device; a CPU tensor goes through pinned memory without waiting for the device (a copy from pageable memory waits)."""
    if v.device.type == "cpu" and torch.device(device).type == "cuda":
        return v.pin_memory().to(device, non_blocking=True)
    return v.to(device)


def per_scene(side):
    """Whether side is a (B,) tensor of sides, one per scene (module docstring, "Zoom in training")."""
    return torch.is_tensor(side) and side.dim() > 0


def zoom_in_out_sides(g, shape, scene):
    """Zoom in training (train_canvas.py --zoom-in-out):
    for each of shape's glimpses, zoom 1 with probability 1/3, else a zoom log-uniform between 1/2 and 2 (2^-u with u uniform
    in [-1, 1]). Returns the resized scene's side floor(scene / 2^u) in px, long, clamped to 1 .. 2 x scene. g: a CPU generator; the
    two draws (u, then the exponent's r) are made in this order whatever their values, so the same generator state gives
    the same sides as in earlier runs."""
    u, r = torch.rand(shape, generator=g), torch.rand(shape, generator=g)
    e = torch.where(u < 1 / 3, torch.zeros_like(u), 2 * r - 1)
    return torch.floor(scene / 2.0 ** e).long().clamp(1, 2 * scene)


def zoom_side(scene, z):
    """The side in px of the scene resized for a glimpse at zoom z (module docstring, "Zoom"): floor(scene x z), by the rule
    tokensets.resized_side uses. z = 1 gives the scene's own side."""
    assert z > 0, f"zoom {z}: must be above 0"
    return int(math.floor(scene * z + 1e-6))


def resize_scene(scenes, side):
    """(B, 3, S, S) uint8 -> (B, 3, side, side) uint8: area averages to reduce, a bicubic filter (align_corners=False) to
    enlarge, rounded and clamped to 0..255; scene by scene."""
    S = scenes.shape[-1]
    if side == S:
        return scenes
    kw = {"mode": "area"} if side < S else {"mode": "bicubic", "align_corners": False}
    return torch.cat([torch.nn.functional.interpolate(scenes[b:b + 1].float(), size=(side, side), **kw).round().clamp(0, 255)
                      .to(scenes.dtype) for b in range(scenes.shape[0])])
