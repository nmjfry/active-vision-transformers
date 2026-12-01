"""Make the foveated glimpses, and define the scene and the canvas grid.

A scene is the square image that the model looks at. The canvas is the model's memory (README). It has one cell per patch of the
scene.

Glimpse. A glimpse is a set of boxes around a fixation. The boxes are small at the fixation and larger further out. The default
pattern is the foveation pattern from Segment This Thing (Schmidt and Newcombe, CVPR 2025). It is written out here, so you do
not need the STT code. The pattern has five levels. From the centre out they are grids of 4, 4, 6, 8 and 10 boxes per side
(GRIDS), with strides 1, 2, 4, 6 and 8 (STRIDES). Each box is averaged down to a 16 x 16 px token in stride x stride blocks
(integer division, as in STT's Foveator). The boxes are therefore 16, 32, 64, 96 and 128 px wide in the scene. The first level
covers the central 64 px at full resolution. Each later level is a ring around the level before it. The outermost level reaches
a field of FIELD = 1280 px.

Pixels outside the scene are 0. A box is valid if any part of it is inside the scene. Boxes outside the scene are skipped. They
are not computed, and they are masked everywhere.

This pattern is only the default. Use tokensets.py to make glimpses from several fixations or from any set of square boxes.

Positions are (row, col) in [-1, 1] over the scene, as in CanViT. Fixations are (x, y) in scene px.

Frames (Frame, FRAMES). A scene is a square cut from an SA-V frame (16:9, with a 720 px short side) at native resolution.
  "crop512"  The default. A 512 px square is cut from the 720 px square of the frame. In training the cut is at a random place.
             Otherwise it starts 96 px from the left and top, which is 6 cells of the 16 px grid. The canvas has 32 x 32 cells
             of 16 px, one per DINOv3 patch of the 512 px crop.
  "720"      The whole 720 px square of the frame. The canvas has 45 x 45 cells of 16 px, one per DINOv3 patch of the 720 px
             scene.
  "1280"     The frame of the first model. It is a 1280 px square with a 32 x 32 canvas of 40 px cells, one per DINOv3 patch of
             the scene seen at 512 px. The module constants (SCENE, GRID, CELL) hold the values of this frame. Code that depends
             on the frame takes a Frame.
The pattern is the same in every frame, so more of the outer boxes fall outside a smaller scene.

Zoom, as the paper defines it. At zoom z, a box of the pattern has side s / z and its centre is at fixation + (centre -
fixation) / z. A zoom above 1 gives finer tokens over a smaller field. A zoom below 1 gives coarser tokens over a wider field.

To zoom, the code resizes the scene. A glimpse at zoom z is taken from the scene resized to side = floor(S z) px (zoom_side), so
z = 2 doubles the side of the scene and z = 0.5 halves it. The scene is reduced by area averaging or enlarged with a bicubic
filter, then rounded to uint8 (resize_scene). The fixation moves to floor(fixation x side / S) in the resized scene. The pattern
is laid out unchanged in the resized scene, so each box covers about 1 / z times its native side of the scene. A box is valid if
it overlaps the resized scene. The boxes, centres, positions and box sides that the canvas model gets come from the resized
scene, scaled back to scene px by S / side (float).

The methods below take side, the side of the resized scene in px. With None or side = S they compute the native glimpse, exactly
as without a zoom.

Zoom in training (train_canvas.py --zoom-in-out). side can also be a (B,) tensor with one side per scene of the batch. The
glimpse then takes the zoom path for every scene, including scenes at side = S. At side = S the zoom path gives the same tokens,
validity, positions and box sides as the native glimpse. Each scene is resized to its own side and placed at the top left of an
empty square as large as the largest side.

Filled centre (fill=True, loading only). The 16 px boxes are dropped. They stay in the pattern so that every other box keeps its
index, but they are never valid. Four 32 px boxes are appended, with their top-left corners at (-32, -32), (0, -32), (-32, 0)
and (0, 0) px from the fixation.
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
FILL_DXY = ((-32, -32), (0, -32), (-32, 0), (0, 0))   # filled centre: corners of the four 32 px tokens, from the fixation
CROP_FROM, CROP_OFF = 720, 96         # native crop: cut from the 720 px square of the frame. Outside training it starts 96 px in


@dataclass(frozen=True)
class Frame:
    """A scene size and its canvas grid (module docstring, "Frames"). scene: side of the scene in px. grid: canvas cells per
    side. There is one cell per DINOv3 patch of the teacher input, which is 16 x grid px wide. crop: 0, or the side of the
    native crop that is cut from the CROP_FROM px square of the frame. The crop is then the scene."""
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
    """Return the frame of a run from its args (scene, canvas_grid, crop)."""
    args = args or {}
    want = (int(args.get("scene") or SCENE), int(args.get("canvas_grid") or GRID), int(args.get("crop") or 0))
    for f in FRAMES.values():
        if (f.scene, f.grid, f.crop) == want:
            return f
    raise SystemExit(f"no frame here has scene {want[0]} px, a {want[1]} x {want[1]} canvas and crop {want[2]}")


def foveation_pattern(token=TOKEN, strides=STRIDES, grids=GRIDS, fill=False):
    """Make the tokens of one glimpse. Returns (N, 2), the x, y of each token's top-left corner in the field, and (N,), each
    token's stride. The corners are in px from the top-left of the field. Level 0 is a full grid. Each later level is the
    ring of its grid around the square of the previous level. The tokens are ordered level by level, and row-major within a
    level (as STT's Foveator.token_corner_indices and token_strides). fill: also append the four tokens of the filled centre."""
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
    """Make the tokens of a glimpse and their geometry, for a batch, on the device. fill: use the filled centre (module
    docstring). frame: the scene and canvas (default FRAMES["1280"])."""

    def __init__(self, device, fill=False, frame=None):
        corner, stride = foveation_pattern(fill=fill)
        self.fill = fill
        self.frame = frame or FRAMES["1280"]
        self.N = len(stride)                                               # the number of boxes in the pattern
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
        """Return whether side means the native glimpse (module docstring, "Zoom"). side is the side of the resized scene in px,
        or None. A (B,) tensor with one side per scene ("Zoom in training") is never native, so every scene takes the zoom
        path."""
        if per_scene(side):
            return False
        return side is None or int(side) == self.frame.scene

    def zoomed(self, fix, side):
        """Return the fixation and the scale of a glimpse at zoom (module docstring, "Zoom"). fix (B, 2) long, in scene px.
        Returns the fixation (B, 2) in the scene resized to side px, and ze (B,) float32, the number of scene px per px of
        the resized scene (S / side). side: one side, or a (B,) tensor with one side per scene."""
        if per_scene(side):
            sb = on_device(side.long(), fix.device)
        else:
            sb = torch.full((fix.shape[0],), int(side), dtype=torch.long, device=fix.device)
        return torch.div(fix * sb[:, None], self.frame.scene, rounding_mode="floor"), self.frame.scene / sb.float()

    def tokens(self, scenes: torch.Tensor, fix: torch.Tensor, side=None):
        """Return the tokens of a glimpse, (B, N, 3, 16, 16) uint8, and valid (B, N) bool. scenes (B, 3, S, S) uint8, on the
        device. fix (B, 2) long: x, y in scene px. Each token pixel is the mean of a stride x stride block, read from an
        integral image. side: take the glimpse at zoom, from the scene resized to side px (module docstring, "Zoom"). None
        means native."""
        B = scenes.shape[0]
        if per_scene(side):                                                # One side per scene (module docstring, "Zoom in
            sb = side.long().tolist()                                      # training"). Resize each scene to its own side
            side = on_device(side, fix.device)                             # and put it at the top left of an empty square.
            valid = self.valid(fix, side)                                  # Sides given on the CPU are read there.
            M = max(self.frame.scene, max(sb))
            big = scenes.new_zeros(B, scenes.shape[1], M, M)
            for b in range(B):
                big[b, :, :sb[b], :sb[b]] = resize_scene(scenes[b:b + 1], sb[b])[0]
            t, _ = Fovea.tokens(self, big, self.zoomed(fix, side)[0])     # (its validity in the frame is not used)
            return t, valid
        if not self.native(side):                                          # zoom: lay out the pattern in the resized scene
            valid = self.valid(fix, side)
            scenes, fix = resize_scene(scenes, int(side)), self.zoomed(fix, side)[0]
            t, _ = Fovea.tokens(self, scenes, fix)                         # (its validity in the frame is not used)
            return t, valid
        # Sum the block of each token pixel from the integral image of the scene. Pixels outside the scene are 0, so the sum
        # of a block is the sum of the part inside the scene, read at the block corners clamped to the scene. An integral
        # image of the field around the fixation would give the same sums. This way avoids cutting that field out per scene,
        # which reads each fixation back from the device, and avoids summing the whole field for every glimpse.
        H, W = scenes.shape[-2:]
        dt = torch.int32 if (H + 1) * (W + 1) * 255 < 2 ** 31 - 1 else torch.int64
        ii = torch.nn.functional.pad(scenes, (1, 0, 1, 0)).cumsum(-1, dtype=dt).cumsum(-2, dtype=dt).flatten(2)
        off = (fix - HALF)[:, None, None, None, :]                         # the field's corner in scene px, (B, 1, 1, 1, 2)
        lo, hi = self.lo[None] + off, self.hi[None] + off                  # (B, N, 16, 16, 2)
        x0, x1 = lo[..., 0].clamp(0, W), hi[..., 0].clamp(0, W)
        y0, y1 = lo[..., 1].clamp(0, H), hi[..., 1].clamp(0, H)
        at = lambda y, x: ii.gather(2, (y * (W + 1) + x).view(B, 1, -1).expand(B, ii.shape[1], -1))  # noqa: E731
        s = at(y1, x1) - at(y1, x0) - at(y0, x1) + at(y0, x0)
        t = (s.view(B, 3, self.N, TOKEN, TOKEN).floor_divide(self.div)).to(torch.uint8)
        return t.permute(0, 2, 1, 3, 4).contiguous(), self.valid(fix)

    def valid_host(self, fix, side=None):
        """Compute valid on the CPU, from CPU copies of the tables. This gives the number of valid tokens without reading from
        the device. fix (B, 2) and side (None, one side, or a (B,) tensor of sides) are on the CPU."""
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
        """Return each token's box in scene px, as its corner (B, N, 2) x, y and its far corner (B, N, 2). side: at zoom, the
        boxes of the resized scene are scaled back to the scene (float, module docstring, "Zoom")."""
        if not self.native(side):
            fr, ze = self.zoomed(fix, side)
            x0 = (fr[:, None, :] - HALF + self.corner[None]).float() * ze[:, None, None]
            return x0, x0 + self.sides(fix, side)[..., None]
        x0 = fix[:, None, :] - HALF + self.corner[None]
        return x0, x0 + self.size[None, :, None]

    def sides(self, fix, side=None):
        """Return (B, N) float, each token's box side in scene px (16 x stride, times S / side at zoom)."""
        if not self.native(side):
            return self.size.float()[None] * self.zoomed(fix, side)[1][:, None]
        return self.size.float()[None].expand(fix.shape[0], -1)

    def valid(self, fix, side=None):
        """Return (B, N) bool, true where the token's box overlaps the scene. With the filled centre, a 16 px token is never
        valid. side: at zoom, the box in the resized scene must overlap the resized scene."""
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
        """Return (B, N, 2), the x, y of the token centres in scene px. At zoom these are the centres of the boxes scaled back
        to the scene."""
        if not self.native(side):
            x0, _ = self.boxes(fix, side)
            return x0 + self.sides(fix, side)[..., None] / 2
        return (fix[:, None, :] - HALF + self.corner[None] + self.size[None, :, None] // 2).float()

    def positions(self, fix, side=None):
        """Return (B, N, 2), the (row, col) of the tokens in [-1, 1] over the scene."""
        c = self.centres(fix, side)
        return torch.stack([c[..., 1], c[..., 0]], -1) / self.frame.scene * 2 - 1

    def cell_level(self, fix, side=None):
        """Return (B, G*G), the level (0 finest .. 4) of the token whose box contains each cell's centre. The level is 5 where
        no token does."""
        cc = cell_centres_px(fix.device, self.frame)
        x0, x1 = self.boxes(fix, side)
        inside = ((cc[None, :, None, :] >= x0[:, None]) & (cc[None, :, None, :] < x1[:, None])).all(-1)   # (B, G*G, N)
        lv = torch.where(inside, self.level.view(1, 1, -1), torch.full_like(self.level.view(1, 1, -1), 5))
        return lv.min(-1).values


def cell_centres_px(device, frame=None):
    """Return (G*G, 2), the x, y centres of the canvas cells in scene px, row-major."""
    frame = frame or FRAMES["1280"]
    c = (torch.arange(frame.grid, device=device).float() + 0.5) * frame.cell
    yy, xx = torch.meshgrid(c, c, indexing="ij")
    return torch.stack([xx.flatten(), yy.flatten()], -1)


def cell_positions(device="cpu", grid=GRID):
    """Return (G*G, 2), the (row, col) of the centres of the canvas cells in [-1, 1], row-major."""
    c = (torch.arange(grid, device=device, dtype=torch.float32) + 0.5) / grid * 2 - 1
    return torch.stack(torch.meshgrid(c, c, indexing="ij"), dim=-1).flatten(0, 1)


def geometry(fov: Fovea, fix, side=None):
    """Return what the canvas model needs to know about a glimpse: which tokens are valid, where they are, and their box sides
    (px, for the size term). side: take the glimpse at zoom (module docstring, "Zoom")."""
    gl = glimpse_positions(fov, fix.shape[0])            # for the token block in the glimpse's own frame (canvas.Cfg.tb_glimpse)
    if not fov.native(side):
        return {"valid": fov.valid(fix, side), "pos": fov.positions(fix, side), "size": fov.sides(fix, side), "pos_gl": gl}
    return {"valid": fov.valid(fix), "pos": fov.positions(fix), "size": fov.size.float()[None].expand(fix.shape[0], -1), "pos_gl": gl}


def glimpse_positions(fov: Fovea, B):
    """Return (B, N, 2), each token's place in the frame of its own glimpse. This is the (row, col) of the box centre relative
    to the fixation, in px of the pattern, divided by scene / 2, which is the unit of "pos". It is the same at every zoom."""
    off = fov.corner.float() + fov.size.float()[:, None] / 2 - HALF
    return (torch.stack([off[:, 1], off[:, 0]], -1) / (fov.frame.scene / 2))[None].expand(B, -1, -1)


def on_device(v, device):
    """Move v to device. A CPU tensor is sent to a CUDA device through pinned memory, so the copy does not wait for the device.
    A copy from pageable memory would wait."""
    if v.device.type == "cpu" and torch.device(device).type == "cuda":
        return v.pin_memory().to(device, non_blocking=True)
    return v.to(device)


def per_scene(side):
    """Return whether side is a (B,) tensor with one side per scene (module docstring, "Zoom in training")."""
    return torch.is_tensor(side) and side.dim() > 0


def zoom_in_out_sides(g, shape, scene):
    """Draw the zooms for training (train_canvas.py --zoom-in-out). Each glimpse in shape gets zoom 1 with probability 1/3.
    Otherwise the zoom is log-uniform between 1/2 and 2, which is 2^-e with e uniform in [-1, 1]. Returns the side of the
    resized scene, floor(scene / 2^e) in px, long, clamped to 1 .. 2 x scene. g: a CPU generator. Both draws (the choice,
    then the exponent) are always made, in this order, so the same generator state gives the same sides."""
    u, r = torch.rand(shape, generator=g), torch.rand(shape, generator=g)
    e = torch.where(u < 1 / 3, torch.zeros_like(u), 2 * r - 1)
    return torch.floor(scene / 2.0 ** e).long().clamp(1, 2 * scene)


def zoom_side(scene, z):
    """Return the side in px of the scene resized for a glimpse at zoom z (module docstring, "Zoom"). This is floor(scene x z),
    the same rule as tokensets.resized_side. z = 1 gives the side of the scene itself."""
    assert z > 0, f"zoom {z}: must be above 0"
    return int(math.floor(scene * z + 1e-6))


def resize_scene(scenes, side):
    """Resize scenes (B, 3, S, S) uint8 to (B, 3, side, side) uint8. A scene is reduced by area averaging or enlarged with a
    bicubic filter (align_corners=False). The result is rounded and clamped to 0..255. The scenes are resized one at a time."""
    S = scenes.shape[-1]
    if side == S:
        return scenes
    kw = {"mode": "area"} if side < S else {"mode": "bicubic", "align_corners": False}
    return torch.cat([torch.nn.functional.interpolate(scenes[b:b + 1].float(), size=(side, side), **kw).round().clamp(0, 255)
                      .to(scenes.dtype) for b in range(scenes.shape[0])])
