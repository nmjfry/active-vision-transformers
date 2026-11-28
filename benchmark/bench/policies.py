"""Fixed look sequences (CanViT paper, arXiv 2603.22570, App. D.1). A sequence is a pure function of its key, so every model and
every machine sees exactly the same looks, and a comparison between models is paired.

A look is (row, col, side): the centre in [-1, 1] with (0, 0) the scene centre and (-1, -1) the top-left corner, and the window
side as a share of the scene side. A model without a window uses the centre only.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

POLICIES = ("R-IID", "F-IID", "C2F", "F2C", "RFS", "U-IID")
# Policies that choose each look from the model's state while it runs, so they have no fixed sequence: EG-C2F (EntropyGuidedC2F).
# A model runs them only if its record names what they read (look_guide); bench/job/tracking.py's rollout drives them.
GUIDED = ("EG-C2F",)
# Policies that place looks around a light detector-tracker's boxes (box_looks; the boxes in bench/items/boxes, made by
# tools/track_boxes.py): Obj takes the objects in turn, Obj-MOV the object that moves most, known beforehand (an oracle).
BOXED = ("Obj", "Obj-MOV")
# Policies that read the ground truth beyond what the task gives (Obj-MOV: which object moves most): kept in the task tables, never a
# model's headline score (site.headline_ready).
# Policies that place each glimpse of a still image inside a region of it (region_looks; bench/job/correspondence.py gives the regions):
# GT-MASK-IID the ground-truth object mask, GT-Obj-IID its box (both oracles), Obj-IID the union of a light detector's boxes, Obj1-IID its
# most confident box (tools/detect_still_boxes.py). One fixation a look, as U-IID; an image without a region gets U-IID places.
REGION = ("GT-MASK-IID", "GT-Obj-IID", "Obj-IID", "Obj1-IID")
ORACLE = ("Obj-MOV", "GT-MASK-IID", "GT-Obj-IID")
# Fixed sequences around a prior over the scene, the same for every image (sequence): CTR-IID ("C-Gaussian") draws each centre from a
# Gaussian at the scene centre with standard deviation CENTRE_SIGMA of the side in each direction (drawn again when it falls outside
# the scene), the side as U-IID's. One fixation a look, as U-IID.
PRIORS = ("CTR-IID",)
CENTRE_SIGMA = 0.10
# Policies whose looks hold several fixations each (avit token sets, case "separate": every fixation's own pattern in one
# look; the model's entry takes run(..., case=...)): a fixation on every tracked object's box centre, then the rest of K
# (box_layout), by layout: MF U-IID; MFS U-IID or, with probability 1/2, around the least covered object (Obj's Gaussian); MFO
# always around the least covered object. MAX_FIXATIONS a look.
# Each layout runs as one of the cases of avit token sets, named by a word (MULTI_CASES): Overlap, separate patterns (every
# fixation's own pattern, the patterns overlapping); Tile and Tile128, the tilings tile64 and tile128 (squares on a grid from the
# scene's corner that do not overlap; the pattern's 96 px ring taken as 64 or 128 px). A policy is named Obj-<layout>-<case word>
# (multi_name), the layout left out for MFO: Obj-Overlap, Obj-Tile, Obj-Tile128. A layout's fixations are the same whatever its case.
MULTI_LAYOUTS = ("MF", "MFS", "MFO")
MULTI_CASES = {"Overlap": "separate", "Tile": "tile64", "Tile128": "tile128"}


def multi_name(layout: str, word: str = "Overlap") -> str:
    """The MULTI policy of a layout (MULTI_LAYOUTS) in the case of a MULTI_CASES word."""
    return "Obj-" + ("" if layout == "MFO" else layout + "-") + word


MULTI_PARTS = {multi_name(layout, word): (layout, word) for word in MULTI_CASES for layout in MULTI_LAYOUTS}
MULTI = tuple(MULTI_PARTS)
MULTI_CASE = "separate"
# The key each box and region policy's random draws are seeded with (rng_for), apart from its name, so a policy's looks do not depend
# on what it is called.
SEED = {"Obj": "BOX-CYC", "Obj-MOV": "BOX-MOV", "Obj-IID": "BOX-IID", "Obj1-IID": "BOX1-IID", "GT-Obj-IID": "GT-BOX-IID",
        "Obj-MF-Overlap": "BOX-MF", "Obj-MFS-Overlap": "BOX-MFS", "Obj-Overlap": "BOX-MFO",
        "Obj-MF-Tile": "BOX-MF-T64", "Obj-MFS-Tile": "BOX-MFS-T64", "Obj-Tile": "BOX-MFO-T64",
        "Obj-MF-Tile128": "BOX-MF-T128", "Obj-MFS-Tile128": "BOX-MFS-T128", "Obj-Tile128": "BOX-MFO-T128"}
MAX_FIXATIONS = 4
BOX_SIGMA = 0.25          # the Gaussian's standard deviation as a share of the box's width and height
BOX_GAUSSIAN_SHARE = 0.5  # each look after the first: from the Gaussian with this probability, else U-IID
MIN_SIDE = 0.05
FULL = (0.0, 0.0, 1.0)


def rng_for(*key) -> np.random.Generator:
    digest = hashlib.sha256(json.dumps(key, sort_keys=True, default=str).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def seed_name(policy: str) -> str:
    """The name a policy's draws are keyed by (SEED; the policy's own name where SEED has none)."""
    return SEED.get(policy, policy)


def random_look(rng: np.random.Generator) -> tuple[float, float, float]:
    """A ~ U[0, (1 - s_min)^2], s = 1 - sqrt(A), centre uniform in the box of half-side sqrt(A)."""
    half = float(np.sqrt(rng.uniform(0.0, (1.0 - MIN_SIDE) ** 2)))
    row, col = rng.uniform(-half, half, 2)
    return float(row), float(col), 1.0 - half


def uniform_look(rng: np.random.Generator) -> tuple[float, float, float]:
    """U-IID: uniform places, as the tinySTT training code samples them (feat_train.plan: torch.randint(0, S) per glance), each centre uniform
    over the whole scene, edges and corners as likely as the middle. R-IID's centres keep CanViT's window inside the scene and so crowd
    the middle (63% of them in the central quarter of the area, against 25% here). A window model gets R-IID's side; its window may then
    reach past the scene's edge."""
    half = float(np.sqrt(rng.uniform(0.0, (1.0 - MIN_SIDE) ** 2)))
    row, col = rng.uniform(-1.0, 1.0, 2)
    return float(row), float(col), 1.0 - half


def centre_look(rng: np.random.Generator) -> tuple[float, float, float]:
    """One look of CTR-IID: the centre from a Gaussian at the scene centre (CENTRE_SIGMA of the side), kept inside the scene by drawing
    again; the side drawn as U-IID's."""
    half = float(np.sqrt(rng.uniform(0.0, (1.0 - MIN_SIDE) ** 2)))
    while True:
        y, x = rng.normal(0.5, CENTRE_SIGMA, 2)
        if 0.0 <= y < 1.0 and 0.0 <= x < 1.0:
            return float(2 * y - 1), float(2 * x - 1), 1.0 - half


def region_looks(policy: str, count: int, region: np.ndarray | None, *key) -> np.ndarray:
    """(count, 3) looks of a REGION policy: each centre uniform over the region's pixels (region (H, W) bool over the scene, any
    resolution; or float weights, a pixel drawn in proportion to its weight; the place uniform inside the chosen pixel), the side drawn
    as U-IID's. An empty or missing region gives U-IID's looks of the same key."""
    rng = rng_for(seed_name(policy), count, *key)
    if region is None or not region.any():
        return sequence("U-IID", count, *key)
    height, width = region.shape
    flat = region.reshape(-1).astype(np.float64)
    cells = np.flatnonzero(flat)
    weights = flat[cells] / flat[cells].sum()
    looks = []
    for _ in range(count):
        cell = int(cells[rng.choice(len(cells), p=weights)] if region.dtype != bool else cells[rng.integers(len(cells))])
        y, x = (cell // width + rng.uniform()) / height, (cell % width + rng.uniform()) / width
        half = float(np.sqrt(rng.uniform(0.0, (1.0 - MIN_SIDE) ** 2)))
        looks.append((2 * y - 1, 2 * x - 1, 1.0 - half))
    return np.asarray(looks, dtype=np.float32)


def draw(policy: str, rng: np.random.Generator) -> tuple[float, float, float]:
    """One fresh look of a random policy, for training a head on the model's output."""
    return {"R-IID": random_look, "U-IID": uniform_look}[policy](rng)


def head_policies(record: dict) -> tuple[str, str]:
    """(train, select): the looks a model's own head trains and is selected on. A head learns the model's output under
    the looks the model was trained with: a model trained with U-IID gets U-IID for both; otherwise CanViT's recipe (App. D.3), R-IID to
    train and F-IID to select, as CanViT trains with F-IID and R-IID."""
    if "U-IID" in (record.get("train_policy_names") or []):
        return "U-IID", "U-IID"
    return "R-IID", "F-IID"


def coarse_to_fine(rng: np.random.Generator, count: int) -> list[tuple[float, float, float]]:
    looks: list[tuple[float, float, float]] = []
    level = 0
    while len(looks) < count:
        n = 2**level
        tiles = [(-1 + (2 * r + 1) / n, -1 + (2 * c + 1) / n, 1 / n) for r in range(n) for c in range(n)]
        looks += [tiles[i] for i in rng.permutation(len(tiles))]
        level += 1
    return looks[:count]


def quadtree_level(level: int) -> list[tuple[float, float, float]]:
    """The level's 2^level x 2^level tiles in row-major order: (row, col) centres and side 2^-level, as coarse_to_fine's tiles."""
    n = 2**level
    return [(-1 + (2 * r + 1) / n, -1 + (2 * c + 1) / n, 1 / n) for r in range(n) for c in range(n)]


class EntropyGuidedC2F:
    """EG-C2F (CanViT paper, App. D.1; canvit_pytorch.policies.entropy.EntropyGuidedC2F, which this follows step for step): C2F's levels
    in order, the whole scene first; within a level, the tile not yet visited whose canvas cells have the highest mean entropy of the
    model's segmentation probe (per cell, over its classes, in nats), recomputed after every look. Deterministic. One instance per
    episode of `count` looks (a frame on video): look(g, entropy) gives look g, entropy being the (G, G) map of the state before it
    (needed only where needs_entropy(g)). Ties go to the first tile in row-major order, as torch.argmax gives them."""

    def __init__(self, count: int, grid: int):
        import torch

        assert grid > 0 and grid & (grid - 1) == 0, f"EG-C2F needs a power-of-two canvas grid, got {grid}"
        self.levels, total = [], 0
        while total < count:
            self.levels.append(quadtree_level(len(self.levels)))
            total += len(self.levels[-1])
        self.starts = [sum(len(tiles) for tiles in self.levels[:i]) for i in range(len(self.levels))]
        centres = (torch.arange(grid, dtype=torch.float32) + 0.5) / grid * 2 - 1      # canvit_pytorch.viewpoint.grid_coords
        self.masks = []
        for tiles in self.levels:
            table = torch.tensor(tiles, dtype=torch.float32)
            rows = (centres - table[:, 0:1]).abs() <= table[:, 2:3]
            cols = (centres - table[:, 1:2]).abs() <= table[:, 2:3]
            self.masks.append(rows.unsqueeze(2) & cols.unsqueeze(1))      # (tiles, G, G): the cells each tile covers
        self.visited = None

    def level_of(self, g: int) -> int:
        return max(i for i, start in enumerate(self.starts) if g >= start)

    def needs_entropy(self, g: int) -> bool:
        return self.level_of(g) > 0

    def look(self, g: int, entropy=None) -> tuple[float, float, float]:
        import torch

        level = self.level_of(g)
        tiles = self.levels[level]
        if level == 0:
            return tiles[0]
        masks = self.masks[level].to(entropy.device)
        if g == self.starts[level]:
            self.visited = torch.zeros(len(tiles), dtype=torch.bool, device=entropy.device)
        cells = masks.sum(dim=(1, 2)).clamp(min=1).float()
        mean = (entropy.float().unsqueeze(0) * masks.float()).sum(dim=(1, 2)) / cells
        chosen = int(mean.masked_fill(self.visited, float("-inf")).argmax())
        self.visited[chosen] = True
        return tiles[chosen]


def box_looks(policy: str, count: int, boxes: dict[int, list | None], mover: int | None, frame: int, *key) -> np.ndarray:
    """(count, 3) looks of a box policy (BOXED) on one frame. boxes: object -> (x0, y0, x1, y1) as shares of the scene's side, or None
    for an object not given yet. The first look is at the centre of the frame's target box; each later look is drawn, with probability
    BOX_GAUSSIAN_SHARE, from a Gaussian around a target box's centre with standard deviations BOX_SIGMA x its height and width (kept
    inside the scene), else as U-IID. Obj: the first look's target is the objects in turn, frame by frame (frame mod their number),
    and each Gaussian look's target an object drawn at random; Obj-MOV: always the object that moves most (mover), or as Obj on a
    frame where it has no box yet. No box on the frame: U-IID throughout. A look's side is drawn as U-IID's (a model without a window
    uses the centre only). key names the sample, view and frame, as sequence()'s."""
    rng = rng_for(seed_name(policy), count, *key)
    present = sorted(o for o, box in boxes.items() if box is not None)
    if not present:
        return np.asarray([uniform_look(rng) for _ in range(count)], dtype=np.float32)

    def centre(o: int) -> tuple[float, float, float, float]:
        x0, y0, x1, y1 = boxes[o]
        return y0 + y1 - 1, x0 + x1 - 1, 2 * (y1 - y0), 2 * (x1 - x0)      # row and column centre, height and width, all in [-1, 1] units

    fixed = policy == "Obj-MOV" and mover in present
    first = mover if fixed else present[frame % len(present)]
    row, col, _, _ = centre(first)
    looks = [(float(row), float(col), uniform_look(rng)[2])]
    for _ in range(count - 1):
        if rng.random() < BOX_GAUSSIAN_SHARE:
            target = mover if fixed else present[int(rng.integers(len(present)))]
            row, col, height, width = centre(target)
            r, c = rng.normal((row, col), (BOX_SIGMA * height, BOX_SIGMA * width))
            looks.append((float(np.clip(r, -1, 1)), float(np.clip(c, -1, 1)), uniform_look(rng)[2]))
        else:
            looks.append(uniform_look(rng))
    return np.asarray(looks, dtype=np.float32)


def multi_layout(policy: str) -> str:
    """The layout of a MULTI policy (MF, MFS or MFO), whatever its case."""
    return MULTI_PARTS[policy][0]


def multi_case(policy: str) -> str:
    """The token-set case a MULTI policy's looks run as (MULTI_CASES)."""
    return MULTI_CASES[MULTI_PARTS[policy][1]]


def box_layout(count: int, boxes: dict[int, list | None], frame: int, *key, policy: str = "Obj-MF-Overlap") -> np.ndarray:
    """(count, 3) fixations of a MULTI frame: first the centre of every object's box on the frame (the objects in turn from frame mod
    their number when there are more than count), then the rest of count. Layout MF: U-IID places. MFS: each, with probability
    BOX_GAUSSIAN_SHARE, a place drawn as Obj's Gaussian looks are (around a box centre, standard deviations BOX_SIGMA x its height
    and width, kept inside the scene) for an object drawn at random among those with the fewest fixations so far (the object then
    has one more), else U-IID. MFO: always such a Gaussian place. No box on the frame: U-IID throughout. Sides as U-IID's (a
    model without a window uses the centre only). key names the sample, view and frame, as sequence()'s."""
    layout = multi_layout(policy)          # the fixations do not depend on the case
    rng = rng_for(seed_name(multi_name(layout)), count, *key)
    present = sorted(o for o, box in boxes.items() if box is not None)
    chosen = [present[(frame + i) % len(present)] for i in range(min(count, len(present)))] if present else []

    def centre(o: int) -> tuple[float, float, float, float]:
        x0, y0, x1, y1 = boxes[o]
        return y0 + y1 - 1, x0 + x1 - 1, 2 * (y1 - y0), 2 * (x1 - x0)      # row, column, height, width in [-1, 1] units

    looks = []
    for o in chosen:
        row, col, _, _ = centre(o)
        looks.append((float(row), float(col), uniform_look(rng)[2]))
    rest = count - len(looks)
    if layout == "MF" or not present:
        looks += [uniform_look(rng) for _ in range(rest)]
        return np.asarray(looks, dtype=np.float32)
    covered = {o: chosen.count(o) for o in present}
    for _ in range(rest):
        if layout == "MFS" and rng.random() >= BOX_GAUSSIAN_SHARE:
            looks.append(uniform_look(rng))
            continue
        fewest = min(covered.values())
        pool = [o for o in present if covered[o] == fewest]
        target = pool[int(rng.integers(len(pool)))]
        covered[target] += 1
        row, col, height, width = centre(target)
        r, c = rng.normal((row, col), (BOX_SIGMA * height, BOX_SIGMA * width))
        looks.append((float(np.clip(r, -1, 1)), float(np.clip(c, -1, 1)), uniform_look(rng)[2]))
    return np.asarray(looks, dtype=np.float32)


def fixation_groups(count: int) -> list[slice]:
    """The looks a frame's count fixations make, in order: MAX_FIXATIONS a look (the boxes' fixations come first)."""
    return [slice(i, min(i + MAX_FIXATIONS, count)) for i in range(0, count, MAX_FIXATIONS)]


def predictive_entropy(logits):
    """(B, classes, G, G) logits -> (B, G, G) entropy of each cell's class distribution, in nats (canvit_pytorch.policies.entropy)."""
    import torch

    log_probs = torch.log_softmax(logits.float(), dim=1)
    return -(log_probs.exp() * log_probs).sum(dim=1)


def sequence(policy: str, count: int, *key) -> np.ndarray:
    """(count, 3) looks. key names the sample, and the view and frame where they apply. F2C depends on the count (CanViT App. D.1)."""
    if policy in GUIDED:
        raise ValueError(f"{policy} chooses each look from the model's state while it runs: it has no fixed sequence")
    if policy in BOXED + MULTI:
        raise ValueError(f"{policy} places its looks around a tracker's boxes of the frame: box_looks, box_layout")
    rng = rng_for(policy, count, *key)
    if policy == "R-IID":
        looks = [random_look(rng) for _ in range(count)]
    elif policy == "F-IID":
        looks = [FULL] + [random_look(rng) for _ in range(count - 1)]
    elif policy == "C2F":
        looks = coarse_to_fine(rng, count)
    elif policy == "F2C":
        looks = coarse_to_fine(rng, count)[::-1]
    elif policy == "U-IID":
        looks = [uniform_look(rng) for _ in range(count)]
    elif policy == "RFS":
        looks = [FULL] * count
    elif policy == "CTR-IID":
        looks = [centre_look(rng) for _ in range(count)]
    else:
        raise ValueError(f"unknown policy {policy}")
    return np.asarray(looks, dtype=np.float32)


def to_pixels(looks: np.ndarray, scene_px) -> np.ndarray:
    """(..., 3) looks -> (..., 2) integer pixel fixations (x, y) inside the scene. scene_px: the square scene's side, or (W, H) of a scene
    that is not square (a native-aspect model's whole image), whose width the column spans and whose height the row spans."""
    width, height = (scene_px, scene_px) if np.isscalar(scene_px) else scene_px
    x = np.clip(np.rint((looks[..., 1] + 1) * width / 2), 0, width - 1)
    y = np.clip(np.rint((looks[..., 0] + 1) * height / 2), 0, height - 1)
    return np.stack([x, y], -1).astype(np.int64)


# The episodes a head on a model's output trains and is selected on (the standard for every head a task needs). A submitted model's:
# the look policy of its own training and as many glimpses as its longest training episode, everything else as CanViT-B's probes are
# trained (CanViT App. D.3: the loss on the map after every glimpse, the head chosen on the last map, a LayerNorm before a head on the
# canvas), from the training episodes its record declares (train_episode, SUBMISSION.md section 2). A baseline's are its authors' own
# recipe (head_episode, record.REFERENCES), as its heads are its authors'.
EPISODE_KINDS = ("glances", "chunks", "fixed", "longest")


def head_episode(record: dict) -> dict:
    """The episodes the heads on this model's output train and are selected on (see above)."""
    if record.get("head_episode"):
        return record["head_episode"]
    train = record.get("train_episode")
    if not train or train.get("kind") not in EPISODE_KINDS:
        raise SystemExit(f"{record.get('model_id')}: the record declares no train_episode (SUBMISSION.md section 2); a head on the model's output needs it")
    if train["kind"] != "glances":
        raise SystemExit(f"{record.get('model_id')}: its training episodes ({train['kind']}) have no longest length; declare the heads' episodes")
    on_canvas = bool(record.get("has_canvas"))
    return {"kind": "longest", "train": train, "source": "canvas" if on_canvas else "output", "layer_norm": on_canvas}


def episode_spec(record: dict) -> dict:
    return head_episode(record)


def episode_length_limit(spec: dict) -> int:
    """The longest episode drawn (chunks: capped where the chance of a longer one is below one in a million)."""
    if spec["kind"] == "glances":
        return spec["warmup_max"] + spec["graded"] * (1 + spec.get("repeat_max", 0))
    if spec["kind"] == "fixed":
        return spec["glimpses"]
    if spec["kind"] == "longest":
        return episode_length_limit(spec["train"])
    return spec["chunk"] * max(1, int(np.ceil(np.log(1e-6) / np.log(1.0 - spec["stop"]))))


def draw_episodes(spec: dict, batch: int, rng: np.random.Generator, select: bool = False, longest: bool = False) -> dict:
    """One training batch of episodes over `batch` scenes, drawn as the model's training drew them.

    glances: warmup_max, graded, stay, return, repeat, repeat_max, cut, policy. Per batch: W warm-up looks (0..warmup_max, no loss),
        then `graded` looks with the loss; graded look k is preceded by repeat looks at the same place with probability `repeat`
        (1..repeat_max of them, no loss), and with probability `cut` every scene switches to another scene of the batch from a random
        graded look (2..graded-1) on. Per scene: each graded look after the first stays at the last place with probability `stay`;
        with probability `return` one graded look (2..graded-1) goes back to the first graded place.
    chunks: chunk, stop, policies. Per batch: the length is whole chunks, stopping after each with probability `stop`; each scene gets
        one rollout per policy from a fresh state, and every look has the loss.
    longest: train (a glances spec). The training episode drawn at its longest: every warm-up look the training could draw, then the
        graded looks, with the training's look policy; every look has the loss (CanViT's probes read the map after every glimpse).
    fixed: glimpses, train, select (a baseline's head recipe). Every episode has `glimpses` looks of the `train` policy, or of the
        `select` policy when select is true (choosing the head), every look with the loss.

    Returns looks (R, L, 3), source (R, L): the scene each look sees (and whose label the canvas after it is scored against), graded
    (R, L) bool, and scene (R,): the scene a rollout starts on."""
    if spec["kind"] == "longest":
        return draw_episodes(spec["train"], batch, rng, longest=True)
    if spec["kind"] == "glances":
        W, G = (spec["warmup_max"] if longest else int(rng.integers(0, spec["warmup_max"] + 1))), spec["graded"]
        look = {"U-IID": uniform_look, "R-IID": random_look}[spec["policy"]]
        reps = [int(rng.integers(1, spec["repeat_max"] + 1)) if rng.random() < spec.get("repeat", 0.0) else 0 for _ in range(G)]
        cut = int(rng.integers(2, G)) if G >= 3 and rng.random() < spec.get("cut", 0.0) else -1
        perm = rng.permutation(batch)
        places = np.array([[look(rng) for _ in range(W + G)] for _ in range(batch)], dtype=np.float32)
        for b in range(batch):
            for k in range(1, G):
                if rng.random() < spec.get("stay", 0.0):
                    places[b, W + k] = places[b, W + k - 1]
            if G >= 3 and rng.random() < spec.get("return", 0.0):
                places[b, W + int(rng.integers(2, G))] = places[b, W]
        looks, source, graded = [], [], []
        scenes = np.arange(batch)
        for k in range(W):
            looks.append(places[:, k]); source.append(scenes); graded.append(longest)
        for k in range(G):
            seen = perm if 0 <= cut <= k else scenes
            for _ in range(reps[k]):
                looks.append(places[:, W + k]); source.append(seen); graded.append(longest)
            looks.append(places[:, W + k]); source.append(seen); graded.append(True)
        return {"looks": np.stack(looks, 1), "source": np.stack(source, 1), "graded": np.tile(np.array(graded)[None], (batch, 1)), "scene": scenes}
    if spec["kind"] == "fixed":
        policy, L = spec["select"] if select else spec["train"], spec["glimpses"]
        if policy == "F-IID":
            looks = [[FULL] + [random_look(rng) for _ in range(L - 1)] for _ in range(batch)]
        elif policy in ("R-IID", "U-IID"):
            looks = [[draw(policy, rng) for _ in range(L)] for _ in range(batch)]
        else:
            raise ValueError(f"unknown head policy {policy}")
        scene = np.arange(batch)
        return {"looks": np.asarray(looks, dtype=np.float32), "source": np.tile(scene[:, None], (1, L)), "graded": np.ones((batch, L), dtype=bool), "scene": scene}
    chunks = 1
    while rng.random() >= spec["stop"]:
        chunks += 1
    L = spec["chunk"] * chunks
    looks, scene = [], []
    for policy in spec["policies"]:
        for b in range(batch):
            if policy == "F-IID":
                looks.append([FULL] + [random_look(rng) for _ in range(L - 1)])
            elif policy == "R-IID":
                looks.append([random_look(rng) for _ in range(L)])
            else:
                raise ValueError(f"unknown training policy {policy}")
            scene.append(b)
    scene = np.array(scene)
    return {"looks": np.asarray(looks, dtype=np.float32), "source": np.tile(scene[:, None], (1, L)), "graded": np.ones((len(scene), L), dtype=bool), "scene": scene}


def describe_episode(spec: dict) -> str:
    if spec["kind"] == "longest":
        train = spec["train"]
        return (f"the longest training episode, {train['warmup_max'] + train['graded']} glimpses of the training's looks ({describe_episode(train)}), the loss after every glimpse, "
                f"on the {spec.get('source', 'output')}" + (" with a LayerNorm" if spec.get("layer_norm") else ""))
    if spec["kind"] == "fixed":
        return (f"{spec['glimpses']} glimpses, {spec['train']} to train and {spec['select']} to select, on the {spec.get('source', 'output')}"
                + (" with a LayerNorm" if spec.get("layer_norm") else ""))
    if spec["kind"] == "glances":
        extra = ", ".join(f"{name} {spec[name]}" for name in ("stay", "return", "repeat", "cut") if spec.get(name))
        return f"0-{spec['warmup_max']} warm-up looks then {spec['graded']} graded looks, {spec['policy']}" + (f" ({extra}{', up to ' + str(spec['repeat_max']) + ' repeats' if spec.get('repeat') else ''})" if extra else "")
    return f"chunks of {spec['chunk']} looks, stop {spec['stop']} after each (mean {spec['chunk'] / spec['stop']:.0f}), one rollout per policy: {', '.join(spec['policies'])}"
