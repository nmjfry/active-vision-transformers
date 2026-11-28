"""Information a model's looks gather from the scene: the x-axis of the metric-information graph of each task.

Per scene pixel, the sample density of the finest token that has covered it so far: a token is TOKEN x TOKEN samples whatever its side,
so a token of side s px gives (TOKEN / s)^2 samples per pixel, at most 1 (a token finer than the scene's pixels gains nothing more, as
the scene is all the model gets). Summed over the scene and divided by its pixel count, it is the share of the scene's pixels seen at
full resolution: 1 for a model that sees every pixel once (DINOv3-B on the 512 px scene). Looking again at a place, or at a coarser
scale than before, adds nothing: the per-pixel maximum, not a sum. It depends only on where the looks fall and the tokens' sides, never
on the image, so no model is run: the looks are the tasks' own (policies.sequence, the box policies around the stored tracker boxes,
EG-C2F's tiles), rebuilt here.

Geometries (geometry(record)):
- "fovea": the feature canvas glimpse (avit.fovea.foveation_pattern): squares about the fixation, sides 64, 128, 384, 768
  and 1280 px at strides 1, 2, 4, 6 and 8, density 1 / stride^2; with the filled centre (160 tokens) the 64 px square's four 32 px
  tokens give it 1/4. With the squares' scale z (geo["zoom"]: the inverse of the model's zoom factor, fovea.py, "Zoom") they are z times larger in scene px. Several fixations a look (Obj-MF-Overlap,
  each its own pattern) count as their union.
- "window": CanViT-B's look, a square window of side half_side x the scene's side, sqrt(tokens) x sqrt(tokens) tokens of TOKEN x
  TOKEN samples, density (samples a side / side)^2.
- A tiled look of several fixations (policies.MULTI_CASES: tile64, tile128), on a square fovea scene: avit
  tokensets.tiling, the frame covered by squares that do not overlap, on a grid from its top-left corner, each 128 px square split
  into four while it reaches within h px of one of the look's fixations (h 192 px under tile128, 384 px under tile64; 64 px for a
  64 px square, 32 px for a 32 px one), down to 16 px; laid out in the frame resized by 1 / zoom, as the token sets are. Every
  square is a multiple of 16 px on that grid, so the per-pixel maximum is exact on 16 px cells. At these scenes a tiling stays under
  the token sets' cap (4 x 172 tokens), so none is merged or removed.

A still task's information is the mean over its scenes after each glimpse; a video task's is per frame, the frame's own K looks (as a
frame's compute is). The exact areas come from the union of the squares (no raster), so the values hold for any scene size. Results
are kept in results/information.json, one entry per task, policy, look count and geometry, as they never change for a geometry.
"""
from __future__ import annotations

import json
import math
import re

import numpy as np

from . import config, policies

TOKEN = 16
STRIDES = (1, 2, 4, 6, 8)
BLOCKS = (64, 128, 384, 768, 1280)       # 16 x stride x tokens a side (4, 4, 6, 8, 10): fovea.GRIDS
TABLE_SCENE = 512                        # the square tables' scene, for the one-pass baselines
DEFINITION = "min(1, (16/side)^2) samples per scene pixel, the finest token so far; fovea squares 64-1280 px; window sqrt(tokens) x 16 samples a side; tilings as avit tokensets.tiling"
STILLS = {"ade": "ade", "ade_square": "ade", "nyu": "nyu", "nyu_whole": "nyu", "imagenet": "imagenet", "imagenet_whole": "imagenet"}
TRACKING = {"davis": "davis", "davis_whole": "davis", "ytvos": "ytvos", "ytvos_whole": "ytvos", "mose": "mose", "mose_whole": "mose"}
STILL_COUNT = 21
CHUNK = 512


def geometry(rec: dict) -> dict | None:
    """The look geometry a record declares, or None for one this module does not know (no information series)."""
    tokens, scene = int(rec.get("tokens_per_look") or 0), int(rec.get("scene_px") or 0)
    if not scene:
        return None
    if rec.get("look_kind") == "window" and tokens and math.isqrt(tokens) ** 2 == tokens:
        return {"kind": "window", "samples": TOKEN * math.isqrt(tokens), "scene": scene}
    if rec.get("look_kind") == "fixation" and tokens in (172, 160):
        native = rec.get("scene_aspect") == "native"
        return {"kind": "fovea", "fill": tokens == 160, "zoom": 1.0 / float(rec.get("zoom") or 1.0), "scene": scene, "native": native}      # a record's zoom is the paper's factor: here its inverse
    return None


def scene_size(geo: dict) -> tuple[int, int]:
    """(W, H): the square scene, or a native-aspect model's 16:9 reference frame at its short side (Adapter.reference_size)."""
    side = geo["scene"]
    return (round(side * 16 / 9), side) if geo.get("native") else (side, side)


def signature(geo: dict) -> str:
    if geo["kind"] == "window":
        return f"window{geo['samples']}-s{geo['scene']}"
    return f"fovea{'-fill' if geo['fill'] else ''}-z{geo['zoom']:g}-s{'x'.join(map(str, scene_size(geo)))}"


# --- looks ---------------------------------------------------------------------------------------------------------------------

def c2f_tiles(count: int) -> np.ndarray:
    """EG-C2F's looks for the information: C2F's levels in order. Within a level its tiles are equal and disjoint, so which it picks
    leaves the information as it is, and row-major order stands in for its choice."""
    looks, level = [], 0
    while len(looks) < count:
        looks += policies.quadtree_level(level)
        level += 1
    return np.asarray(looks[:count], np.float32)


def still_names(family: str) -> list[str]:
    """The scenes whose looks a still task draws (policies.sequence's key). NYUv2's names are in its split file on the cluster, not
    here: stand-in names of its 654 scenes give looks drawn as its own are (the information depends on the draws only)."""
    if family == "ade":
        return [f"ADE_val_{i:08d}" for i in range(1, 2001)]
    if family == "imagenet":
        return [f"ILSVRC2012_val_{i:08d}" for i in range(1, 50001)]
    return [f"nyu_test_{i:03d}" for i in range(654)]


def tracker_boxes(dataset: str) -> dict | None:
    path = config.CODE_ROOT / "bench" / "items" / "boxes" / f"{dataset}.json"
    return json.loads(path.read_text()) if path.exists() else None


def frame_looks(dataset: str, whole: bool, policy: str, k: int) -> list[np.ndarray] | None:
    """Every frame's K looks of a tracking policy, as bench/job/tracking.py's rollout makes them (frames and boxes from the stored
    tracker boxes, whose videos are the task's). None where the task has no such looks (box policies on the whole frame)."""
    found = tracker_boxes(dataset)
    if found is None:
        return None
    if policy in policies.GUIDED:
        return [c2f_tiles(k)]          # the same tiles every frame
    if (policy in policies.BOXED or policy in policies.MULTI) and whole:
        return None
    out = []
    for video, entry in found["videos"].items():
        for t in range(entry["frames"]):
            boxes = {int(o): b[t] for o, b in entry["boxes"].items()}
            if policy in policies.MULTI:
                out.append(policies.box_layout(k, boxes, t, "tracking", video, 0, t, policy=policy))
            elif policy in policies.BOXED:
                out.append(policies.box_looks(policy, k, boxes, entry["mover"], t, "tracking", video, 0, t))
            elif policy in policies.POLICIES + policies.PRIORS:
                out.append(policies.sequence(policy, k, "tracking", video, 0, t))
            else:
                return None
    return out


# --- geometry of a look ----------------------------------------------------------------------------------------------------------

def fovea_squares(looks: np.ndarray, geo: dict) -> tuple[np.ndarray, np.ndarray]:
    """looks (B, N, 3) -> (B, N, L, 4) squares x0, y0, x1, y1 in scene px, one per level, and (L,) densities, highest first."""
    W, H = scene_size(geo)
    fix = policies.to_pixels(looks, (W, H) if geo.get("native") else W).astype(np.float64)       # (B, N, 2) x, y
    scale = 1.0
    if geo["zoom"] != 1.0:      # fovea.py, "Zoom": the pattern laid out in the scene resized to floor(S / z), scaled back
        side = int(W // geo["zoom"])
        scale = W / side
        fix = np.floor(fix * side / W) * scale
    half = np.asarray(BLOCKS, np.float64)[None, None, :, None] * scale / 2
    centre = fix[:, :, None, :]
    squares = np.concatenate([centre - half, centre + half], -1)                                   # (B, N, L, 4)
    squares[..., 0::2] = squares[..., 0::2].clip(0, W)
    squares[..., 1::2] = squares[..., 1::2].clip(0, H)
    density = np.minimum(1.0, 1.0 / (np.asarray(STRIDES, np.float64) * scale) ** 2)
    if geo["fill"]:
        density[0] = min(1.0, 1.0 / (2 * scale) ** 2)
    return squares, density


def window_squares(looks: np.ndarray, geo: dict) -> tuple[np.ndarray, np.ndarray]:
    """looks (B, N, 3) -> (B, N, 4) windows in scene px and (B, N) their densities."""
    W, H = scene_size(geo)
    side = looks[..., 2].astype(np.float64) * min(W, H)
    cx, cy = (looks[..., 1] + 1) * W / 2, (looks[..., 0] + 1) * H / 2
    squares = np.stack([cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2], -1)
    squares[..., 0::2] = squares[..., 0::2].clip(0, W)
    squares[..., 1::2] = squares[..., 1::2].clip(0, H)
    return squares, np.minimum(1.0, (geo["samples"] / np.maximum(side, 1e-9)) ** 2)


TILE_REACH = {"tile64": 384, "tile128": 192}      # how near a fixation a 128 px square is split (tokensets.tiling's h[128])


def tiling_sides(fixations: np.ndarray, side: int, case: str) -> np.ndarray:
    """fixations (B, F, 2) x, y in a square frame's px -> (B, n, n) the side of the square that holds each 16 px cell of the frame
    (n = ceil(side / 16), rows first) in the tiling of the case (tokensets.tiling)."""
    n = -(-side // TOKEN)
    start = np.arange(n) * TOKEN
    fx, fy = fixations[..., 0][..., None].astype(np.int64), fixations[..., 1][..., None].astype(np.int64)      # (B, F, 1)
    sides = np.full((len(fixations), n, n), TOKEN, np.int64)
    decided = np.zeros(sides.shape, bool)
    for square, reach in ((128, TILE_REACH[case]), (64, 64), (32, 32)):
        lo = (start // square) * square
        hi = np.minimum(lo + square, side)
        near_x, near_y = (lo < fx + reach) & (hi > fx - reach), (lo < fy + reach) & (hi > fy - reach)      # (B, F, n)
        split = (near_y[:, :, :, None] & near_x[:, :, None, :]).any(1)
        sides[~split & ~decided] = square
        decided |= ~split
    return sides


def tiled_after(places: np.ndarray, geo: dict, case: str) -> np.ndarray:
    """places (B, count, 2) fixations x, y in scene px, MAX_FIXATIONS a look (policies.fixation_groups), each look a tiling of the
    case -> (B,) the information after all of them."""
    S = geo["scene"]
    side = max(TOKEN, int(math.floor(S / geo["zoom"] + 1e-6)))      # the resized frame (tokensets.resized_side, f = 1 / zoom)
    frame = np.asarray(places, np.int64) * side // S
    edges = np.minimum(np.arange(-(-side // TOKEN) + 1) * TOKEN, side)
    area = np.diff(edges)[:, None] * np.diff(edges)[None, :]
    best = np.zeros((len(frame), len(area), len(area)))
    for group in policies.fixation_groups(frame.shape[1]):
        density = np.minimum(1.0, (TOKEN * side / (tiling_sides(frame[:, group], side, case) * S)) ** 2)
        best = np.maximum(best, density)
    return (best * area).sum((1, 2)) / side ** 2


def multi_counted(geo: dict, policy: str) -> bool:
    """Whether this module counts a MULTI policy's looks on the geometry: separate patterns on any fovea scene, tilings on a square one."""
    return geo["kind"] == "fovea" and (separate(policy) or not geo.get("native"))


def multi_after(looks: np.ndarray, geo: dict, policy: str) -> np.ndarray | None:
    """looks (B, count, 3) of a MULTI policy -> (B,) the information after all count fixations: their union for separate patterns
    (each fixation its own fovea), the tilings for a tiled case; None for a geometry without either (a window, a native scene)."""
    if not multi_counted(geo, policy):
        return None
    if separate(policy):
        return info_after(looks, geo)[:, -1]
    return tiled_after(policies.to_pixels(np.asarray(looks), geo["scene"]), geo, policies.multi_case(policy))


def cells(squares: np.ndarray):
    """Coordinate compression of each sample's squares (B, N, 4): the cells between their edges, (B, Y, X, N) whether square n covers
    the cell, and (B, Y, X) the cells' areas."""
    xs = np.sort(np.concatenate([squares[..., 0], squares[..., 2]], 1), 1)
    ys = np.sort(np.concatenate([squares[..., 1], squares[..., 3]], 1), 1)
    cx, cy = (xs[:, 1:] + xs[:, :-1]) / 2, (ys[:, 1:] + ys[:, :-1]) / 2
    inx = (cx[:, :, None] > squares[:, None, :, 0]) & (cx[:, :, None] < squares[:, None, :, 2])
    iny = (cy[:, :, None] > squares[:, None, :, 1]) & (cy[:, :, None] < squares[:, None, :, 3])
    return iny[:, :, None, :] & inx[:, None, :, :], np.diff(ys, axis=1)[:, :, None] * np.diff(xs, axis=1)[:, None, :]


def union_after(squares: np.ndarray) -> np.ndarray:
    """(B, N, 4) -> (B, N): the area the first n squares cover together, n = 1..N."""
    B, N, _ = squares.shape
    cover, area = cells(squares)
    first = np.where(cover.any(-1), cover.argmax(-1), N)                       # the first square to cover each cell
    flat = (first + (N + 1) * np.arange(B)[:, None, None]).ravel()
    return np.cumsum(np.bincount(flat, weights=area.ravel(), minlength=B * (N + 1)).reshape(B, N + 1)[:, :N], 1)


def info_after(looks: np.ndarray, geo: dict, multi: bool = False) -> np.ndarray:
    """looks (B, N, 3) -> (B, N) information after each look, a share of the scene's pixels. The fovea's densities fall level by level
    outwards and each level's square holds the inner ones, so the area seen at density >= that of level l is the union of the level-l
    squares: the information is the sum over levels of (d_l - d_l+1) x that area."""
    W, H = scene_size(geo)
    out = []
    for start in range(0, len(looks), CHUNK):
        part = np.asarray(looks[start:start + CHUNK])
        if geo["kind"] == "fovea":
            squares, density = fovea_squares(part, geo)
            steps = density - np.append(density[1:], 0.0)
            total = sum(steps[l] * union_after(squares[:, :, l]) for l in range(len(density)) if steps[l] > 0)
        else:
            squares, density = window_squares(part, geo)
            cover, area = cells(squares)
            seen = np.maximum.accumulate(np.where(cover, density[:, None, None, :].astype(np.float32), np.float32(0)), axis=-1)      # (B, Y, X, N)
            total = (seen * area[..., None]).sum((1, 2))
        out.append(total / (W * H))
    return np.concatenate(out)


# --- the tasks' values, kept ----------------------------------------------------------------------------------------------------

class Cache:
    """results/information.json: {"definition": ..., "values": {"<geometry>|<task family>|<whole>|<policy>|<count>": value}}. A still
    entry is the list after each glimpse, a video entry the mean per frame."""

    def __init__(self):
        self.path = config.results_dir() / "information.json"
        found = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.values = found.get("values", {}) if found.get("definition") == DEFINITION else {}
        self.changed = False
        self._looks: dict = {}

    def save(self) -> None:
        if self.changed and self.path.parent.is_dir():
            temporary = self.path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps({"definition": DEFINITION, "values": self.values}))
            temporary.replace(self.path)

    def still(self, task: str, policy: str, geo: dict) -> list[float] | None:
        """Information after each of the still task's 21 glimpses, mean over its scenes."""
        family = STILLS.get(task)
        if family is None or (geo["kind"] == "window" and policy in policies.MULTI):
            return None
        key = f"{signature(geo)}|{family}|still|{policy}|{STILL_COUNT}"
        if key not in self.values:
            if policy in policies.GUIDED:
                looks = c2f_tiles(STILL_COUNT)[None]
            elif policy in policies.POLICIES + policies.PRIORS:
                if (family, policy) not in self._looks:
                    self._looks[(family, policy)] = np.stack([policies.sequence(policy, STILL_COUNT, family, name, 0) for name in still_names(family)])
                looks = self._looks[(family, policy)]
            else:
                return None
            self.values[key] = [round(float(v), 6) for v in info_after(looks, geo).mean(0)]
            self.changed = True
        return self.values[key]

    def still_multi(self, task: str, policy: str, count: int, geo: dict) -> float | None:
        """Mean information of a still MULTI row's count fixations (bench/job/still_looks.py), over the images of the detector's
        boxes file (every image of the task, by its own name)."""
        family = STILLS.get(task)
        if family is None or policy not in policies.MULTI or not multi_counted(geo, policy):
            return None
        key = f"{signature(geo)}|{family}|still|{policy}|{count}"
        if key not in self.values:
            from .job import still_looks

            names = sorted(still_looks.boxes(family)["images"])
            self.values[key] = round(float(multi_after(still_looks.multi_looks(policy, count, family, names, 0), geo, policy).mean()), 6)
            self.changed = True
        return self.values[key]

    def frame(self, task: str, policy: str, k: int, geo: dict) -> float | None:
        """Mean information of a frame's own K looks in the tracking task."""
        dataset = TRACKING.get(task)
        if dataset is None or (policy in policies.MULTI and not multi_counted(geo, policy)):
            return None
        whole = task.endswith("_whole")
        key = f"{signature(geo)}|{dataset}|{'whole' if whole else 'square'}|{policy}|{k}"
        if key not in self.values:
            cached = (dataset, whole, policy, k)
            if cached not in self._looks:
                self._looks[cached] = frame_looks(dataset, whole, policy, k)
            looks = self._looks[cached]
            if looks is None:
                return None
            seen = multi_after(np.stack(looks), geo, policy) if policy in policies.MULTI else info_after(np.stack(looks), geo)[:, -1]
            self.values[key] = round(float(seen.mean()), 6)
            self.changed = True
        return self.values[key]


def separate(policy: str) -> bool:
    """Whether a MULTI policy's looks are each fixation's own pattern (policies.MULTI_CASE), counted as the union of their squares; a
    tiled case (policies.MULTI_CASES: tile64, tile128) is counted by its tilings (tiled_after)."""
    return policies.multi_case(policy) == policies.MULTI_CASE


def one_pass_share(spec: dict | None) -> float | None:
    """A baseline that sees an N x N input once (its FLOPs spec names "<model> NxN"): min(1, (N / 512)^2) of the square tables' scene.
    None for any other baseline (a paper's value, an image at its own aspect)."""
    found = re.search(r" (\d+)x(\d+)$", (spec or {}).get("one_pass") or "")
    if not found or found.group(1) != found.group(2):
        return None
    return min(1.0, (int(found.group(1)) / TABLE_SCENE) ** 2)
