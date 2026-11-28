"""Tracking (DINOv3 paper, arXiv 2508.10104, App. D.5): features of every frame, each object's mask spread by patch similarity from the
frame it is given in (object_spans: the first frame it occupies a cell of the 32 x 32 grid, frame 0 for most), J and F at native
resolution. No head is trained. The default setting is the row selected in the paper's Table 27; a setting the
model declares in its record is scored beside it. The features are not kept.

Every frame is cut to its largest centred square and resized to the scene; the teacher and the scorer cut the same square from the frame
and its masks, so what leaves the square leaves the task. The paper keeps the whole frame at a short side of 480 to 1440 px.

DAVIS 2017 val as released. For YouTube-VOS and MOSE the paper splits the annotated training videos 80/20 and evaluates on the 20%:
690 YouTube-VOS videos and 301 MOSE videos (it says the validation answers sit behind an evaluation server; MOSE's release still has
only first-frame masks for validation, while YouTube-VOS 2019's official download now carries them). The paper's lists are not
published; ours are drawn the same way with a fixed seed (bench/items), from the videos with an object in their first frame. Unlike the
paper, which tracks first-frame objects only, an object entering later is given when it first occupies a cell."""
from __future__ import annotations

import io
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .. import colors, policies, teachers
from . import checks as C
from .adapter import Adapter, centre_box

PAPER_ROW = {"past_frames": 7, "neighbourhood": None, "shape": "square", "top_k": 5, "temperature": 0.2}
FRAME_SIZE = (256, 256)       # the viewer's frame, the centre square
MASK_SIZE = (128, 128)
EXPLAIN_FRAMES = (8, 24, 45)
# Boundary pictures: 1 matched prediction, 2 unmatched prediction, 3 matched truth, 4 missed truth. Colours as on the explanation pages.
BOUNDARY_PALETTE = [0, 0, 0, 42, 120, 214, 235, 104, 52, 42, 120, 214, 27, 175, 122]


def jf(per_video: dict[str, dict]) -> tuple[float, float]:
    """J and F in percent over all objects of the given videos, as the official DAVIS table averages them."""
    objects = [o for video in per_video.values() for o in video.values()]
    return 100 * float(np.mean([o["j"] for o in objects])), 100 * float(np.mean([o["f"] for o in objects]))


def row_label(row: dict) -> str:
    shape = "circle" if row.get("shape") == "circle" else "square"
    near = "no neighbourhood limit" if row["neighbourhood"] is None else f"{shape} radius {row['neighbourhood']}"
    return f"label propagation: past {row['past_frames']}, {near}, top-{row['top_k']}, temperature {row['temperature']}"


DATASETS = {
    "davis": {"name": "DAVIS 2017 val", "frames": "JPEGImages/480p", "masks": "Annotations/480p"},
    "ytvos": {"name": "YouTube-VOS 2019, 690 of the training videos", "frames": "train/JPEGImages", "masks": "train/Annotations"},
    "mose": {"name": "MOSE, 301 of the training videos", "frames": "train/JPEGImages", "masks": "train/Annotations"},
}


crop_box = centre_box      # the square Adapter.centre_square cuts
# The "their preferable" tables (tasks *_whole): the whole frame, nothing cut away, squashed to the model's square scene
# and the teacher's 512², scored on the whole frame at native size. Set by run(); one task per job process. A native-aspect model
# (record "scene_aspect": "native", Adapter.whole) gets the whole frame at its own aspect instead, short side scene_px, and its teacher
# sees the same scene (teacher_features), so the output and the teacher have the same cells; the result's scene is NATIVE.
WHOLE = False
NATIVE = "whole, aspect kept"
DATASET = "davis"      # the set run() scores, which the box policies read their boxes of; set by run() and in each worker
BOXES = Path(__file__).resolve().parents[1] / "items" / "boxes"     # tools/track_boxes.py: a tracker's boxes per set, shared by every model
_BOX_CACHE: dict = {}


def tracker_boxes(dataset: str) -> dict:
    """The tracker's boxes of a set (policies.BOXED), read once."""
    if dataset not in _BOX_CACHE:
        path = BOXES / f"{dataset}.json"
        if not path.exists():
            raise SystemExit(f"{', '.join(policies.BOXED)}: no tracker boxes for {dataset} ({path}; tools/track_boxes.py makes them)")
        _BOX_CACHE[dataset] = json.loads(path.read_text())
    return _BOX_CACHE[dataset]


def scene_size(adapter: Adapter, path: Path):
    """The model's scene for a frame of this video: (W, H) of a native-aspect model's whole frame, else the square side."""
    if WHOLE and getattr(adapter, "native", False):
        with Image.open(path) as image:
            return adapter.native_size(*image.size)
    return adapter.scene_px


def cut_box(width: int, height: int) -> tuple[int, int, int, int]:
    return (0, 0, width, height) if WHOLE else centre_box(width, height)


def display_size(height: int, width: int) -> tuple[int, int]:
    """The viewer's frame: the centre square at 256², or the whole frame 256 high at its own aspect."""
    return (int(round(256 * width / height)), 256) if WHOLE else FRAME_SIZE


def load_masks(paths: list[Path]) -> list[np.ndarray]:
    """Each mask cut to the centre square, at native resolution, object ids kept."""
    masks = []
    for path in paths:
        with Image.open(path) as image:
            masks.append(np.array(image.crop(cut_box(*image.size))))
    return masks


def video_files(root: Path, video: str, task: str = "davis") -> tuple[list[Path], list[Path]]:
    """The annotated frames of a video and their masks, in order."""
    spec = DATASETS[task]
    masks = sorted((root / spec["masks"] / video).glob("*.png"))
    frames = [root / spec["frames"] / video / f"{mask.stem}.jpg" for mask in masks]
    assert masks and all(frame.exists() for frame in frames), f"{video}: {len(masks)} masks, frames missing"
    return frames, masks


@torch.no_grad()
def video_scenes(adapter: Adapter, frames: list[Path]) -> torch.Tensor:
    """Every frame's scene of one video, read and cut once for all its rollouts: (F, 3, H, W) uint8 on the CPU."""
    scenes = []
    for path in frames:
        with Image.open(path) as image:
            scenes.append(adapter.whole(image) if WHOLE else adapter.centre_square(image))
    return torch.stack(scenes)


def plain_looks(policy: str, k: int, video: str, view: int, t: int) -> np.ndarray:
    """The K looks (K, 3) of frame t for a policy that chooses them without the model (not guided, not several fixations a look)."""
    if policy in policies.BOXED:
        found = tracker_boxes(DATASET)["videos"][video]
        return policies.box_looks(policy, k, {int(o): boxes[t] for o, boxes in found["boxes"].items()}, found["mover"], t, "tracking", video, view, t)
    return policies.sequence(policy, k, "tracking", video, view, t)


def batchable(policy: str) -> bool:
    """A policy whose looks come from the policy alone: its rollouts are independent of each other and go in one batch (rollout_batch)."""
    return policy not in policies.GUIDED and policy not in policies.MULTI


def rollout(adapter: Adapter, frames: list[Path], policy: str, k: int, view: int, video: str, reset: bool, scenes: torch.Tensor | None = None) -> tuple[np.ndarray, np.ndarray, float]:
    """Features (F, G, G, D) read after each frame's last look (D: the teacher's width), the looks (F, K, 3), and ms per look. A guided
    policy (policies.GUIDED, EG-C2F) chooses each of a frame's K looks from the canvas after the one before, an episode of K looks per
    frame as C2F's; the time a look takes then includes reading the canvas through the record's look_guide probe. scenes: the video's
    scenes read once (video_scenes), else each frame is read here."""
    guided = policy in policies.GUIDED
    kept_canvas = adapter.keep_canvas
    adapter.keep_canvas = kept_canvas or guided      # a guided policy reads the canvas after every look
    state = adapter.start(1)
    outputs, looks, spent, count = [], [], 0.0, 0
    for t, path in enumerate(frames):
        if reset:
            state = adapter.start(1)
        if scenes is not None:
            scene = scenes[t][None]
        else:
            with Image.open(path) as image:
                scene = (adapter.whole(image) if WHOLE else adapter.centre_square(image))[None]
        size = (scene.shape[-1], scene.shape[-2]) if WHOLE and getattr(adapter, "native", False) else None
        if policy in policies.MULTI:      # the frame's fixations, MAX_FIXATIONS a look, each look one token set
            found = tracker_boxes(DATASET)["videos"][video]
            frame_looks = policies.box_layout(k, {int(o): boxes[t] for o, boxes in found["boxes"].items()}, t, "tracking", video, view, t, policy=policy)
            began = time.perf_counter()
            for group in policies.fixation_groups(k):
                state = adapter.look_multi(state, scene, adapter.places(frame_looks[group], size)[None], policies.multi_case(policy))
                count += group.stop - group.start
            spent += time.perf_counter() - began
        elif guided:
            guide = policies.EntropyGuidedC2F(k, adapter.grid)
            frame_looks = np.zeros((k, 3), np.float32)
            began = time.perf_counter()
            for g in range(k):
                frame_looks[g] = guide.look(g, adapter.guide_entropy(state) if guide.needs_entropy(g) else None)
                state = adapter.look(state, scene, adapter.places(frame_looks[g:g + 1], size))
                count += 1
            spent += time.perf_counter() - began
        else:
            frame_looks = plain_looks(policy, k, video, view, t)
            places = adapter.places(frame_looks, size)
            began = time.perf_counter()
            for place in places:
                state = adapter.look(state, scene, place[None])
                count += 1
            spent += time.perf_counter() - began
        looks.append(frame_looks)
        outputs.append(adapter.read(state)[0].cpu())
    adapter.keep_canvas = kept_canvas
    return torch.stack(outputs).numpy(), np.stack(looks), 1000 * spent / max(count, 1)


@torch.no_grad()
def rollout_batch(adapter: Adapter, scenes: torch.Tensor, specs: list[tuple[str, int]], k: int, video: str, reset: bool) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """rollout for several rows of one K and one state at once, a batch element per row (specs: (policy, view), batchable policies):
    each of a frame's K looks is one call for all of them. Returns rollout's (features, looks, ms) per row; the features are kept in
    float16, which holds them exactly (Adapter.read passes them through float16). ms: the batch's time per look (the rows' recorded
    ms per look comes from timed_looks)."""
    batch = len(specs)
    size = (scenes.shape[-1], scenes.shape[-2]) if WHOLE and getattr(adapter, "native", False) else None
    state = adapter.start(batch)
    outputs = [[] for _ in specs]
    looks = [[] for _ in specs]
    spent, count = 0.0, 0
    for t in range(len(scenes)):
        if reset:
            state = adapter.start(batch)
        chosen = [plain_looks(policy, k, video, view, t) for policy, view in specs]
        places = np.stack([adapter.places(c, size) for c in chosen])      # (B, K, 2 or 3)
        scene = scenes[t][None].expand(batch, *scenes.shape[1:])
        began = time.perf_counter()
        for g in range(k):
            state = adapter.look(state, scene, places[:, g])
            count += 1
        spent += time.perf_counter() - began
        read = adapter.read(state).half().cpu()
        for b in range(batch):
            outputs[b].append(read[b])
            looks[b].append(chosen[b])
    ms = 1000 * spent / max(count, 1)
    return [(torch.stack(outputs[b]).numpy(), np.stack(looks[b]), ms) for b in range(batch)]


RESET_BATCH = 64      # (row, frame) episodes a call with the memory reset every frame (rollout_reset); env BENCH_RESET_BATCH overrides


@torch.no_grad()
def rollout_reset(adapter: Adapter, scenes: torch.Tensor, specs: list[tuple[str, int]], k: int, video: str) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """rollout with the memory reset every frame, for one or more rows at once (specs: (policy, view)): each frame's K looks start from a
    fresh state, so every (row, frame) episode is independent of the others, and up to RESET_BATCH of them go in one batch. The rows are
    batchable policies (any number), or one row of a guided policy (EG-C2F: each episode chooses its looks from its own canvas) or of
    several fixations a look. Returns rollout's (features, looks, ms) per row, the features in float16 (exact, as rollout_batch)."""
    import os

    first = specs[0][0]
    kind = "plain" if batchable(first) else "guided" if first in policies.GUIDED else "multi"
    assert all(batchable(policy) for policy, _ in specs) if kind == "plain" else len(specs) == 1, specs
    frames = len(scenes)
    size = (scenes.shape[-1], scenes.shape[-2]) if WHOLE and getattr(adapter, "native", False) else None
    largest = max(1, int(os.environ.get("BENCH_RESET_BATCH", RESET_BATCH)))
    episodes = [(b, t) for b in range(len(specs)) for t in range(frames)]
    features = [[None] * frames for _ in specs]
    looks = [[None] * frames for _ in specs]
    kept_canvas = adapter.keep_canvas
    adapter.keep_canvas = kept_canvas or kind == "guided"      # a guided policy reads the canvas after every look
    spent, count = 0.0, 0
    for start in range(0, len(episodes), largest):
        chunk = episodes[start:start + largest]
        batch_scenes = scenes[[t for _, t in chunk]]
        state = adapter.start(len(chunk))
        began = time.perf_counter()
        if kind == "plain":
            chosen = [plain_looks(specs[b][0], k, video, specs[b][1], t) for b, t in chunk]
            places = np.stack([adapter.places(c, size) for c in chosen])      # (n, K, 2 or 3)
            for g in range(k):
                state = adapter.look(state, batch_scenes, places[:, g])
                count += 1
        elif kind == "multi":      # each look one token set of up to MAX_FIXATIONS fixations, as rollout
            policy, view = specs[0]
            found = tracker_boxes(DATASET)["videos"][video]
            chosen = [policies.box_layout(k, {int(o): boxes[t] for o, boxes in found["boxes"].items()}, t, "tracking", video, view, t, policy=policy) for _, t in chunk]
            places = np.stack([adapter.places(c, size) for c in chosen])
            for group in policies.fixation_groups(k):
                state = adapter.look_multi(state, batch_scenes, places[:, group], policies.multi_case(policy))
                count += group.stop - group.start
        else:      # guided: one EntropyGuidedC2F a episode, each fed its own canvas's entropy
            guides = [policies.EntropyGuidedC2F(k, adapter.grid) for _ in chunk]
            chosen = [np.zeros((k, 3), np.float32) for _ in chunk]
            for g in range(k):
                entropy = policies.predictive_entropy(adapter.guide_logits(adapter.canvas(state))) if guides[0].needs_entropy(g) else None
                for i, guide in enumerate(guides):
                    chosen[i][g] = guide.look(g, entropy[i] if entropy is not None else None)
                places = np.stack([adapter.places(c[g:g + 1], size)[0] for c in chosen])
                state = adapter.look(state, batch_scenes, places)
                count += 1
        spent += time.perf_counter() - began
        read = adapter.read(state).half().cpu()
        for i, (b, t) in enumerate(chunk):
            features[b][t] = read[i]
            looks[b][t] = chosen[i]
    adapter.keep_canvas = kept_canvas
    ms = 1000 * spent / max(count, 1)
    return [(torch.stack(features[b]).numpy(), np.stack(looks[b]), ms) for b in range(len(specs))]


def video_rollouts(adapter: Adapter, frames: list[Path], scenes: torch.Tensor, batch: list[tuple[str, int, int]], video: str,
                   states: tuple[str, ...] = ("keep", "reset")) -> dict:
    """{row: {state: (features, looks, ms)}} for one batch of rows (row_batches) of one video. Memory carried: batchable rows in one batch
    (rollout_batch), any other row alone (rollout). Memory reset every frame: every row's frames in batches of episodes (rollout_reset)."""
    specs = [(row[0], row[2]) for row in batch]
    k = batch[0][1]
    found = {row: {} for row in batch}
    for state in states:
        if state == "reset":
            outs = rollout_reset(adapter, scenes, specs, k, video)
        elif len(batch) == 1 and not batchable(batch[0][0]):
            outs = [rollout(adapter, frames, batch[0][0], k, batch[0][2], video, False, scenes)]
        else:
            outs = rollout_batch(adapter, scenes, specs, k, video, False)
        for row, out in zip(batch, outs, strict=True):
            found[row][state] = out
    return found


BATCH_OUTPUT_GB = 6.0      # host memory a worker gives one batch's outputs (both states), in GB; env BENCH_BATCH_GB overrides


def row_batches(rows: list[tuple[str, int, int]], frames: int, grid: int, width: int = 1024) -> list[list[tuple[str, int, int]]]:
    """The batchable rows in batches: rows of one K together, as many as BATCH_OUTPUT_GB holds of their float16 outputs for both states
    (a long video's batches are smaller). Other rows (guided, several fixations a look) go alone, as one-row batches."""
    import os

    budget = float(os.environ.get("BENCH_BATCH_GB", BATCH_OUTPUT_GB)) * 1e9
    per_row = 2 * frames * grid * grid * width * 2      # keep and reset, float16
    largest = max(1, int(budget // per_row))
    batches, by_k = [], {}
    for row in rows:
        if batchable(row[0]):
            by_k.setdefault(row[1], []).append(row)
        else:
            batches.append([row])
    for k_rows in by_k.values():
        batches += [k_rows[i:i + largest] for i in range(0, len(k_rows), largest)]
    return batches


# When an object starts: its true mask is given at the first frame it occupies a cell of the protocol's 32 x 32 grid in
# the scored scene (the centre square, or the whole frame): the mask resized to the grid by nearest, as label propagation receives it
# (eval.labelprop.first_segmentation). An object entering by a sliver has no cell yet, so a mask given then would be empty and the
# object never tracked. Every method gets the mask at that frame, as YouTube-VOS gives objects that first appear mid-video and as SAM
# 2.1's --track_object_appearing_later_in_video and Cutie use it; for most objects it is frame 0. Each is scored from the next frame
# to the end of the video by each set's official rule: DAVIS and MOSE leave out the last frame (davis2017-evaluation), YouTube-VOS
# scores to the end. An object that never occupies a cell is not tracked.
LAST_FRAME_SCORED = {"davis": False, "mose": False, "ytvos": True}
START_GRID = 32
OBJECTS_RULE = "given at the first frame it occupies a cell of the 32 x 32 grid"


def grid_cells(mask: np.ndarray, object_id: int, grid: int = START_GRID) -> int:
    return int((np.array(Image.fromarray(mask).resize((grid, grid), Image.NEAREST)) == object_id).sum())


def object_spans(masks: list[np.ndarray], dataset: str) -> dict[int, tuple[int, int]]:
    """{object: (start, last scored frame)} for objects with at least one scored frame."""
    last = len(masks) - (1 if LAST_FRAME_SCORED[dataset] else 2)
    spans = {}
    for object_id in sorted({int(v) for mask in masks for v in np.unique(mask)} - {0, 255}):
        start = next((t for t, mask in enumerate(masks) if (mask == object_id).any() and grid_cells(mask, object_id) > 0), None)
        if start is not None and start < last:
            spans[object_id] = (start, last)
    return spans


def explain_cells(propagation, features: torch.Tensor, row, t: int) -> dict:
    """For every cell of frame t, the cells it takes its label from: the first frame, frames where an object was given, and the
    recent ones, top-k by similarity."""
    h, w = propagation.h, propagation.w
    sources = [propagation.frame1_feat] + [anchor[0] for anchor in propagation.anchors] + [pair[0] for pair in list(propagation.que.queue)]
    query = F.normalize(features.reshape(h * w, -1), dim=1)
    keys = F.normalize(torch.cat(sources, dim=1), dim=0)
    logits = query @ keys / row.temperature
    weights, ids = torch.exp(logits - logits.amax(dim=1, keepdim=True)).topk(row.topk, dim=1)
    weights = weights / weights.sum(dim=1, keepdim=True)
    recent = len(propagation.que.queue)
    return {"sources": [0] + [anchor[2] for anchor in propagation.anchors] + list(range(max(1, t - recent), t)), "context": (ids // (h * w)).cpu().numpy().astype(np.uint8),
            "cell": (ids % (h * w)).cpu().numpy().astype(np.uint16), "weight": (weights.cpu().numpy() * 255).round().astype(np.uint8)}


class BoundaryTruth:
    """The ground truth's half of the DAVIS boundary measure (davis2017.metrics.f_measure, no void pixels, bound_th 0.008) for one
    video: each object's boundary pixels and dilated boundary in each frame, computed once and kept for every row scored on the video.
    f() does the prediction's half and the same counts, so it gives db_eval_boundary's values exactly (tests/test_boundary_truth.py)."""

    def __init__(self, truth: np.ndarray, bound_th: float = 0.008):
        from skimage.morphology import disk

        self.truth = truth
        self.shape = truth.shape[1:]
        self.disk = disk(bound_th if bound_th >= 1 else np.ceil(bound_th * np.linalg.norm(self.shape))).astype(np.uint8)
        self.kept: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

    def truth_half(self, object_id: int, t: int) -> tuple[np.ndarray, np.ndarray]:
        """(flat indices of the truth's boundary pixels, its dilated boundary as packed bits) of an object in frame t."""
        key = (object_id, t)
        if key not in self.kept:
            import cv2
            from davis2017.metrics import _seg2bmap

            gt = self.truth[t] == object_id
            boundary = _seg2bmap(gt * np.logical_not(np.zeros_like(gt).astype(bool)))
            dilated = cv2.dilate(boundary.astype(np.uint8), self.disk)
            self.kept[key] = (np.flatnonzero(boundary), np.packbits(dilated.astype(bool)))
        return self.kept[key]

    def f(self, object_id: int, first: int, prediction: np.ndarray) -> np.ndarray:
        """F per frame of prediction (frames, H, W), one object's mask in frames first, first + 1, ...: db_eval_boundary(truth == object_id,
        prediction) over those frames."""
        import cv2
        from davis2017.metrics import _seg2bmap

        values = np.zeros(len(prediction))
        cells = self.shape[0] * self.shape[1]
        for i, mask in enumerate(prediction):
            truth_boundary, packed = self.truth_half(object_id, first + i)
            boundary = _seg2bmap(mask * np.logical_not(np.zeros_like(mask).astype(bool)))
            dilated = cv2.dilate(boundary.astype(np.uint8), self.disk)
            n_fg, n_gt = int(np.count_nonzero(boundary)), len(truth_boundary)
            if n_fg == 0 and n_gt > 0:
                precision, recall = 1, 0
            elif n_fg > 0 and n_gt == 0:
                precision, recall = 0, 1
            elif n_fg == 0 and n_gt == 0:
                precision, recall = 1, 1
            else:      # f_measure's sums of boundary * dilated (0/1 maps): the counts where both are set
                truth_dilated = np.unpackbits(packed, count=cells).reshape(self.shape).astype(bool)
                precision = int(np.count_nonzero(boundary & truth_dilated)) / float(n_fg)
                recall = int(np.count_nonzero(dilated.ravel()[truth_boundary])) / float(n_gt)
            values[i] = 0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        return values


def score(features: np.ndarray, masks: list[np.ndarray], row: dict, device: str = "cpu", explain_frames: tuple[int, ...] = (), dataset: str = "davis",
          boundaries: BoundaryTruth | None = None) -> dict:
    """J and F per object and per frame with the official measures (object_spans: from the frame after the object is given to the
    end of the video), the labels at the masks' size, and optionally the evidence behind chosen frames. masks: the scored scene's
    (load_masks). j_frames and f_frames hold frames 1 to F-1, None where the object is not scored. boundaries: the video's BoundaryTruth,
    shared by the rows scored on it (made here if not given)."""
    import copy

    from davis2017.metrics import db_eval_iou
    from .labelprop import OnlinePropagation, Row, first_segmentation, label_propagation, native_labels

    class Propagation(OnlinePropagation):
        """DINO's online propagation, with frames where an object was given kept beside the first one, as the first one is kept."""

        def __init__(self, first_feat, first_seg, setting):
            super().__init__(first_feat, first_seg, setting)
            self.anchors: list[list] = []

        def step(self, feat: torch.Tensor, given: dict[int, np.ndarray] | None = None, t: int = 0) -> torch.Tensor:
            feats = [self.frame1_feat] + [anchor[0] for anchor in self.anchors] + [pair[0] for pair in list(self.que.queue)]
            segs = [self.first_seg] + [anchor[1] for anchor in self.anchors] + [pair[1] for pair in list(self.que.queue)]
            seg, feat_tar = label_propagation(feat.reshape(self.h * self.w, -1), self.h, self.w, feats, segs, topk=self.row.topk, temperature=self.row.temperature,
                                              mask_neighborhood=self.mask)
            for object_id, cells in (given or {}).items():       # the new object's mask laid over the propagated labels
                where = torch.from_numpy(cells).to(seg.device)
                seg[0, :, where] = 0
                seg[0, object_id, where] = 1
            if given:
                self.anchors.append([feat_tar, seg.clone(), t])
            if self.que.qsize() == self.row.n_last_frames:
                self.que.get()
            self.que.put([feat_tar, copy.deepcopy(seg)])
            return seg

    height, width = masks[0].shape
    rows, cols = features.shape[1:3]          # the output's cells: G x G, or a native scene's H / cell x W / cell
    spans = object_spans(masks, dataset)
    channels = max([*spans, int(masks[0].max() if masks[0].max() != 255 else 0)], default=0) + 1
    tensors = torch.from_numpy(features).to(device)
    first = first_segmentation(Image.fromarray(masks[0]), rows, cols).float()
    if first.shape[1] < channels:          # channels for objects that enter later
        first = torch.cat([first, torch.zeros(1, channels - first.shape[1], rows, cols)], 1)
    first = first[:, :channels]
    setting = Row(row["past_frames"], row["neighbourhood"], row.get("shape", "square"), row["top_k"], row["temperature"])
    propagation = Propagation(tensors[0], first, setting)
    starts: dict[int, list[int]] = {}
    for object_id, (start, _) in spans.items():
        if start > 0:
            starts.setdefault(start, []).append(object_id)
    labels, explained = [masks[0]], {}
    for t in range(1, len(features)):
        if t in explain_frames:
            explained[t] = explain_cells(propagation, tensors[t], setting, t)
        given = None
        if t in starts:
            small = np.array(Image.fromarray(masks[t]).resize((cols, rows), Image.NEAREST))
            given = {object_id: small == object_id for object_id in starts[t]}
        found = native_labels(propagation.step(tensors[t], given, t), ori_h=height, ori_w=width).cpu().numpy().astype(np.uint8)
        for object_id in starts.get(t, []):     # the given frame shows the given mask, as a VOS method outputs it
            found[masks[t] == object_id] = object_id
        labels.append(found)
    labels = np.stack(labels)
    truth = np.stack(masks)
    boundaries = boundaries if boundaries is not None else BoundaryTruth(truth)
    per_object, j_frames, f_frames = {}, {}, {}
    for object_id, (start, last) in spans.items():
        gt, pred = truth[start + 1:last + 1] == object_id, labels[start + 1:last + 1] == object_id
        j, f = db_eval_iou(gt, pred).astype(float), boundaries.f(object_id, start + 1, pred)
        j_frames[object_id] = [None] * start + j.tolist() + [None] * (len(masks) - 1 - last)
        f_frames[object_id] = [None] * start + f.tolist() + [None] * (len(masks) - 1 - last)
        per_object[object_id] = {"j": float(j.mean()), "f": float(f.mean()), "start": start, "last": last}
    return {"objects": per_object, "object_ids": list(spans), "j_frames": j_frames, "f_frames": f_frames, "labels": labels, "truth": truth, "explain": explained}


def boundary_map(prediction: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """The DAVIS boundary measure drawn, one object, native size. Values as in BOUNDARY_PALETTE."""
    import cv2
    from davis2017.metrics import _seg2bmap
    from skimage.morphology import disk

    radius = int(np.ceil(0.008 * np.linalg.norm(truth.shape)))
    pred_edge, truth_edge = _seg2bmap(prediction), _seg2bmap(truth)
    pred_dilated = cv2.dilate(pred_edge.astype(np.uint8), disk(radius).astype(np.uint8))
    truth_dilated = cv2.dilate(truth_edge.astype(np.uint8), disk(radius).astype(np.uint8))
    picture = np.zeros(truth.shape, np.uint8)
    picture[(truth_edge > 0) & (pred_dilated > 0)] = 3
    picture[(truth_edge > 0) & (pred_dilated == 0)] = 4
    picture[(pred_edge > 0) & (truth_dilated > 0)] = 1
    picture[(pred_edge > 0) & (truth_dilated == 0)] = 2
    return picture


def boundary_png(labels: np.ndarray, truth: np.ndarray, objects: list[int]) -> bytes:
    """All objects of one frame on one picture, lines thickened for drawing only, at the viewer's frame size."""
    import cv2

    drawn = np.zeros(truth.shape, np.uint8)
    for object_id in objects:
        picture = boundary_map(labels == object_id, truth == object_id)
        for value in (4, 2, 3, 1):
            drawn[cv2.dilate((picture == value).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = value
    image = Image.fromarray(drawn, "P").resize(display_size(*truth.shape), Image.NEAREST)
    image.putpalette(BOUNDARY_PALETTE)
    buffer = io.BytesIO()
    image.save(buffer, "PNG", transparency=0)
    return buffer.getvalue()


def small_labels(labels: np.ndarray) -> np.ndarray:
    return np.stack([np.asarray(Image.fromarray(frame).resize(MASK_SIZE, Image.NEAREST)) for frame in labels])


def consecutive_change(features: np.ndarray) -> np.ndarray:
    """1 - cosine between each frame's output and the previous one, averaged over cells."""
    unit = features / np.maximum(np.linalg.norm(features, axis=-1, keepdims=True), 1e-9)
    return 1 - (unit[1:] * unit[:-1]).sum(-1).mean((1, 2))


def packed(items: list[bytes]) -> tuple[np.ndarray, np.ndarray]:
    return np.frombuffer(b"".join(items), dtype=np.uint8), np.array([len(item) for item in items])


def scored_arrays(scored: dict, features: np.ndarray, basis: colors.Basis) -> dict:
    """What a viewer page needs of one set of features: small and fetchable, on any row or the teacher."""
    rows, cols = features.shape[1:3]
    boundary, sizes = packed([boundary_png(labels, truth, scored["object_ids"]) for labels, truth in zip(scored["labels"], scored["truth"], strict=True)])
    explain_frames = sorted(scored["explain"])
    arrays = {
        "labels": small_labels(scored["labels"]), "feature_rgb": colors.to_rgb(basis, features.reshape(len(features), rows * cols, -1)).reshape(len(features), rows, cols, 3),
        "change": consecutive_change(features).astype(np.float32), "boundary_bytes": boundary, "boundary_sizes": sizes,
        "j_frames": json.dumps({str(k): list(v) for k, v in scored["j_frames"].items()}), "f_frames": json.dumps({str(k): list(v) for k, v in scored["f_frames"].items()}),
        "explain_frames": np.array(explain_frames, dtype=np.int64), "explain_sources": json.dumps([scored["explain"][t]["sources"] for t in explain_frames]),
    }
    for name in ("context", "cell", "weight"):
        arrays[f"explain_{name}"] = np.stack([scored["explain"][t][name] for t in explain_frames]) if explain_frames else np.zeros((0, rows * cols, 5), np.uint8)
    return arrays


def teacher_features(teacher, frames: list[Path], device: str, native=None) -> np.ndarray:
    """The model's teacher on each frame's centre square at 512 px (the existing evaluation's transform, which squashed the whole frame;
    bench/job/teacher.py brings it to the teacher's own normalisation and side). native: for a native-aspect model's whole frames,
    Adapter.native_size; the teacher then sees the whole frame at the model's scene size (the same transform with that size), a cell
    per 16 px, so its map has the output's cells."""
    from canvit_pytorch.benchmarks.ade20k.dataset import EvaluationTransform

    transform = EvaluationTransform(512).image_transform      # Resize((512, 512)), ToTensor, ImageNet normalisation
    out = []
    for path in frames:
        with Image.open(path) as image:
            if native is None:
                tensor = transform(image.convert("RGB").crop(cut_box(*image.size)))[None].to(device)
                rows = cols = 32
            else:
                from torchvision import transforms as T

                width, height = native(*image.size)
                rows, cols = height // 16, width // 16
                tensor = T.Compose([T.Resize((height, width)), *transform.transforms[1:]])(image.convert("RGB"))[None].to(device)
        with torch.no_grad():
            patches = teacher(tensor.float()).patches
        out.append(patches.reshape(rows, cols, -1).float().half().float().cpu())
    return torch.stack(out).numpy()


def write_page(folder: Path, video: str, scored: dict, looks: np.ndarray, features: np.ndarray, teacher: np.ndarray, basis: colors.Basis, scene_px) -> None:
    unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)  # noqa: E731
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / f"{video}.npz", looks=looks, scene_px=scene_px, cosine=(unit(features) * unit(teacher)).sum(-1).mean((1, 2)).astype(np.float32), **scored_arrays(scored, features, basis))


def write_shared(folder: Path, video: str, frames: list[Path], scored: dict, teacher: np.ndarray, basis: colors.Basis) -> None:
    """What every model shares for one video: small frames, truth, the teacher's own page, and the colour basis."""
    folder.mkdir(parents=True, exist_ok=True)
    jpegs = []
    for path in frames:
        buffer = io.BytesIO()
        with Image.open(path) as image:
            image.convert("RGB").crop(cut_box(*image.size)).resize(display_size(image.height, image.width), Image.LANCZOS).save(buffer, "JPEG", quality=84)
        jpegs.append(buffer.getvalue())
    frame_bytes, frame_sizes = packed(jpegs)
    np.savez_compressed(folder / f"{video}.npz", frame_bytes=frame_bytes, frame_sizes=frame_sizes, truth=small_labels(scored["truth"]), object_ids=np.array(scored["object_ids"]),
                        basis_mean=basis.mean, basis_components=basis.components, basis_low=basis.low, basis_high=basis.high, **scored_arrays(scored, teacher, basis))


def mean_cosine(features: np.ndarray, teacher: np.ndarray) -> float:
    """The output's cosine similarity with DINOv3-B's features of the same frame, averaged over the 32 x 32 cells and the frames. One
    frame at a time, so a long video needs no copy of its whole feature stack."""
    total = 0.0
    for output, target in zip(features, teacher, strict=True):
        a, b = output.astype(np.float32).reshape(-1, output.shape[-1]), target.astype(np.float32).reshape(-1, target.shape[-1])
        total += float(((a * b).sum(-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-9)).mean())
    return total / max(len(features), 1)


def process_video(adapter, teacher, root: Path, out: Path, videos: list[str], number: int, rows: list[tuple[str, int, int]], settings: list[dict], device: str,
                  dataset_task: str, delivered=None, stats=None) -> dict:
    """One video: its teacher, then every row's rollouts (rows of one K a batch, row_batches; video_rollouts), scored and dropped. Returns what run() keeps of it. stats: the task view's
    standardisation for the output's MSE against the teacher (bench/job/mse.py), None without a teacher."""
    video = videos[number]
    is_paper = lambda setting: row_label(setting) == row_label(PAPER_ROW)  # noqa: E731  (settings reach worker processes as copies)
    explain_of = lambda frames: tuple(t for t in EXPLAIN_FRAMES if t < len(frames) - 1)  # noqa: E731
    states = ("keep", "reset")
    frames, mask_paths = video_files(root, video, dataset_task)
    masks = load_masks(mask_paths)
    boundaries = BoundaryTruth(np.stack(masks))      # the truth's half of F, once for every row of the video
    teacher_found: dict[str, dict] = {}
    items: dict[tuple, dict] = {(row, state): {} for row in rows for state in states}
    row_checks: dict[tuple, dict] = {(row, state): {} for row in rows for state in states}
    # The raw-space check compares an output with the teacher on the next video of the list: its middle frame.
    native = adapter.native_size if WHOLE and getattr(adapter, "native", False) else None     # a native-aspect model's whole frames
    size = scene_size(adapter, frames[0])
    middle = None
    if teacher is not None and len(videos) > 1:
        next_frames, _ = video_files(root, videos[(number + 1) % len(videos)], dataset_task)
        middle = teacher_features(teacher, [next_frames[len(next_frames) // 2]], device, native)[0]
    teacher_video = basis = None
    if teacher is not None:
        teacher_video = teacher_features(teacher, frames, device, native)
        basis = colors.fit_basis(teacher_video[0].reshape(-1, teacher_video.shape[-1]))
        for setting in settings:
            found = score(teacher_video, masks, setting, device, explain_of(frames) if is_paper(setting) else (), dataset=dataset_task, boundaries=boundaries)
            teacher_found[row_label(setting)] = found["objects"]
            if is_paper(setting):
                write_shared(out / "shared", video, frames, found, teacher_video, basis)
    scenes = video_scenes(adapter, frames) if delivered is None else None

    def outputs_of(batch: list[tuple[str, int, int]]) -> dict:
        """{row: {state: (features, looks, ms)}} for one batch of rows (row_batches)."""
        if delivered is not None:
            found = {}
            for row in batch:
                policy, k, view = row
                looks_of = np.stack([policies.sequence(policy, k, "tracking", video, view, t) for t in range(len(frames))])
                found[row] = {state: (delivered.video(row, state, video, len(frames)), looks_of, 0.0) for state in states}
            return found
        return video_rollouts(adapter, frames, scenes, batch, video, states)

    batches = [[row] for row in rows] if delivered is not None else row_batches(rows, len(frames), adapter.grid)
    for batch in batches:
        batch_outputs = outputs_of(batch)
        for row in batch:
            policy, k, view = row
            outputs = {state: (np.asarray(features, dtype=np.float32), looks, ms) for state, (features, looks, ms) in batch_outputs.pop(row).items()}
            for state, (features, looks, ms) in outputs.items():
                checks = row_checks[(row, state)]
                checks["first_frames_equal"] = C.first_frames_equal(outputs["keep"][0], outputs["reset"][0])
                if teacher_video is not None:
                    if middle is not None:
                        checks["raw_space"] = C.raw_space(features, middle, teachers.of(adapter.record).raw_floor)
                    if state == "reset":
                        checks["reset_alignment"] = C.reset_alignment(features, teacher_video)
                if policy == "R-IID" and state == "keep" and k == 1:
                    places = policies.to_pixels(looks[:, -1], size)
                    checks["look_alignment"] = C.look_alignment(features, places, size)
                similarity = mean_cosine(features, teacher_video) if teacher_video is not None else None
                error = stats.video(features, teacher_video) if stats is not None and teacher_video is not None else None
                for setting in settings:
                    wants_page = is_paper(setting) and basis is not None and view == 0
                    found = score(features, masks, setting, device, explain_of(frames) if wants_page else (), dataset=dataset_task, boundaries=boundaries)
                    items[(row, state)][row_label(setting)] = {"objects": found["objects"], "ms_per_look": ms, "cosine": similarity, "mse": error}
                    if wants_page:
                        write_page(out / f"{policy}_K{k}_v{view}_{state}" / "page", video, found, looks, features, teacher_video, basis, size)
    return {"video": video, "teacher": teacher_found, "items": items, "checks": row_checks}


# Worker processes (run(..., workers > 1)): each holds its own model and teacher on the rank's GPU and takes whole videos, so the
# CPU-bound scoring (J and F at native size, the viewer pages) of many videos runs at once and keeps the GPU busy. The per-video
# computation is process_video's, unchanged.
_WORKER: dict = {}


def _worker_start(model_folder: str, record: dict, device: str, whole: bool, with_teacher: bool, job: dict) -> None:
    global WHOLE, DATASET
    import cv2

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    WHOLE = whole
    DATASET = job["dataset_task"]
    if device.startswith("cuda"):
        torch.cuda.set_device(torch.device(device) if ":" in device else 0)      # "cuda" without an index: the job's one GPU
    teacher = None
    if with_teacher:      # the model's own teacher (bench/teachers.py), as the main process loads it
        from .. import teachers
        from .teacher import load as load_teacher

        teacher = load_teacher(teachers.of(record), device)
    _WORKER.update(adapter=Adapter(Path(model_folder), record, device), teacher=teacher, device=device, **job)


def _worker_video(number: int) -> dict:
    w = _WORKER
    began = time.perf_counter()
    found = process_video(w["adapter"], w["teacher"], w["root"], w["out"], w["videos"], number, w["rows"], w["settings"], w["device"], w["dataset_task"], stats=w.get("stats"))
    found["seconds"] = time.perf_counter() - began
    return found


def parallel_videos(model_folder: str, record: dict, root: Path, out: Path, videos: list[str], rows: list, settings: list[dict], device: str, dataset_task: str,
                    with_teacher: bool, workers: int, stats=None) -> list[dict]:
    """process_video for every video, shared out over the torchrun ranks (one GPU each) and over worker processes on each rank's GPU.
    Every rank gets every video's result; the order is the list's."""
    import multiprocessing

    distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
    rank, world = (torch.distributed.get_rank(), torch.distributed.get_world_size()) if distributed else (0, 1)
    if distributed:
        torch.distributed.barrier()      # rank 0 has made the stage folder the pages go to
    mine = list(range(rank, len(videos), world))
    lengths = {number: len(list((root / DATASETS[dataset_task]["masks"] / videos[number]).glob("*.png"))) for number in mine}
    mine.sort(key=lambda number: -lengths[number])      # longest first, so no worker is left with a long video at the end
    job = {"root": root, "out": out, "videos": videos, "rows": rows, "settings": settings, "dataset_task": dataset_task, "stats": stats}
    found, began = [], time.perf_counter()
    context = multiprocessing.get_context("spawn")
    # A worker that dies without a Python error (the job's memory limit kills the largest process) breaks the pool; a
    # multiprocessing.Pool would replace it and wait for its video forever. The videos not done yet go to a new pool with fewer workers.
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from concurrent.futures.process import BrokenProcessPool

    remaining, size = list(mine), min(workers, max(len(mine), 1))
    while remaining:
        try:
            with ProcessPoolExecutor(size, mp_context=context, initializer=_worker_start, initargs=(model_folder, record, device, WHOLE, with_teacher, job)) as pool:
                futures = {pool.submit(_worker_video, number): number for number in remaining}
                for future in as_completed(futures):
                    item = future.result()
                    found.append(item)
                    remaining.remove(futures[future])
                    if len(found) % 10 == 0 or len(found) == len(mine):
                        print(f"rank {rank}: {len(found)}/{len(mine)} videos, {time.perf_counter() - began:.0f} s (last {item['seconds']:.0f} s)", flush=True)
        except BrokenProcessPool:
            size = max(1, size * 3 // 4)
            print(f"rank {rank}: a worker died ({len(remaining)} videos left); a new pool of {size} workers takes them", flush=True)
    if distributed:
        gathered: list = [None] * world
        torch.distributed.all_gather_object(gathered, found)
        found = [item for part in gathered for item in part]
    by_video = {item["video"]: item for item in found}
    return [by_video[video] for video in videos]


@torch.no_grad()
def timed_looks(adapter: Adapter, root: Path, video: str, rows: list, dataset_task: str) -> dict:
    """ms per look of each row and state, timed on one video with the GPU to itself: with workers the videos run side by side on a
    shared GPU, so their own timings measure the sharing, not the model."""
    frames, _ = video_files(root, video, dataset_task)
    frames = frames[:8]
    return {(row, state): rollout(adapter, frames, row[0], row[1], row[2], video, state == "reset")[2] for row in rows for state in ("keep", "reset")}


def run(adapter: Adapter, record: dict, root: Path, out: Path, videos: list[str], rows: list[tuple[str, int, int]], teacher, n_expected: int, device: str, task: str = "davis",
        whole: bool = False, delivered=None, workers: int = 1, model_folder: str = "", all_videos: list[str] | None = None, store: Path | None = None) -> list[dict]:
    """rows: (policy, K, view), each run keep and reset on the same looks. One video at a time (process_video): its teacher, then every
    row's rollouts, a batch of rows at a time (row_batches), scored and dropped, so memory holds one video whatever the set's size. Rows are written when every video is in. Pages
    cover view 0. whole: the whole frame squashed to the scene, results under the task <task>_whole. delivered: outputs a submitter
    extracted (bench/job/extracted.Delivered, SUBMISSION.md section 1), read instead of running the model. workers > 1 (with the model's
    folder): videos run in that many worker processes per GPU and are shared out over torchrun's ranks; only rank 0 writes the rows.
    all_videos: the task's full list, which the MSE statistics are drawn from whatever part of it this run scores; store: the teacher's
    folder of shared heads, where they are kept (bench/job/mse.py)."""
    global WHOLE, DATASET
    WHOLE = whole
    DATASET = task
    boxed = sorted({row[0] for row in rows if row[0] in policies.BOXED + policies.MULTI})
    if boxed and (whole or delivered is not None):
        raise SystemExit(f"{', '.join(boxed)}: the tracker's boxes are of the centre square, and the policy runs the model itself")
    tracker = {k: v for k, v in tracker_boxes(task).items() if k != "videos"} if boxed else None
    guided = sorted({row[0] for row in rows if row[0] in policies.GUIDED})
    if guided and delivered is not None:
        raise SystemExit(f"{', '.join(guided)} reads the model's canvas while it runs: outputs extracted beforehand cannot have it")
    if guided and not (record.get("look_guide") or {}).get("probe"):
        raise SystemExit(f"{', '.join(guided)}: the record declares no look_guide probe for the policy to read")
    dataset_task, task = task, f"{task}_whole" if whole else task
    stats = None
    native = whole and getattr(adapter, "native", False)
    if teacher is not None and delivered is None and not native:      # the frames of the task's videos are its scenes (a native
        # model's scenes keep each video's aspect, so per-position statistics have no one grid: no MSE for it)
        from .mse import load_or_fit

        listing = [path for video in (all_videos or videos) for path in video_files(root, video, dataset_task)[0]]
        stats = load_or_fit(store, task, len(listing), lambda chosen: teacher_features(teacher, [listing[i] for i in chosen], device))
    own = record.get("labelprop")
    settings = [PAPER_ROW] + ([own] if own and row_label(own) != row_label(PAPER_ROW) else [])
    states = ("keep", "reset")
    teacher_objects: dict[str, dict] = {row_label(setting): {} for setting in settings}
    items = {(row, state): {row_label(setting): {} for setting in settings} for row in rows for state in states}
    row_checks: dict[tuple, dict] = {(row, state): {} for row in rows for state in states}
    began = time.perf_counter()
    parallel = workers > 1 and delivered is None and model_folder
    if parallel:
        done = parallel_videos(model_folder, record, root, out, videos, rows, settings, device, dataset_task, teacher is not None, workers, stats)
        if torch.distributed.is_available() and torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
            return []
        timing = timed_looks(adapter, root, videos[0], rows, dataset_task)
        for item in done:
            for key, by_label in item["items"].items():
                for value in by_label.values():
                    value["ms_per_look"] = timing[key]
        print(f"{len(videos)}/{len(videos)} videos, {time.perf_counter() - began:.0f} s", flush=True)
    else:
        done = []
        for number in range(len(videos)):
            done.append(process_video(adapter, teacher, root, out, videos, number, rows, settings, device, dataset_task, delivered, stats))
            if (number + 1) % 25 == 0 or number + 1 == len(videos):
                print(f"{number + 1}/{len(videos)} videos, {time.perf_counter() - began:.0f} s", flush=True)
        if delivered is None:      # a batch's own time covers several rows a look: ms per look from timed_looks, as with workers
            timing = timed_looks(adapter, root, videos[0], rows, dataset_task)
            for item in done:
                for key, by_label in item["items"].items():
                    for value in by_label.values():
                        value["ms_per_look"] = timing[key]
    for item in done:
        video = item["video"]
        for label, objects in item["teacher"].items():
            teacher_objects[label][video] = objects
        for key, by_label in item["items"].items():
            for label, value in by_label.items():
                items[key][label][video] = value
        for key, checks in item["checks"].items():
            for name, value in checks.items():
                row_checks[key].setdefault(name, {})[video] = value
    teacher_same_samples = {label: sum(jf(found)) / 2 for label, found in teacher_objects.items() if found}
    for label, value in teacher_same_samples.items():
        print(f"teacher {label}: J&F {value:.1f} on {len(videos)} videos", flush=True)
    empty = [video for video in videos if not next(iter(items.values()))[row_label(PAPER_ROW)][video]["objects"]] if rows else []
    summaries = []
    for row in rows:
        policy, k, view = row
        for state in states:
            for setting in settings:
                label = row_label(setting)
                found = items[(row, state)][label]
                j, f = jf({video: found[video]["objects"] for video in videos})
                folder = out / f"{policy}_K{k}_v{view}_{state}{'' if setting is PAPER_ROW else '_own_row'}"
                folder.mkdir(parents=True, exist_ok=True)
                summary = {
                    "task": task, "dataset": DATASETS[dataset_task]["name"], "policy": policy, "budget": f"K={k}", "view": view, "state": state, "head": label,
                    "value": (j + f) / 2, "j": j, "f": f, "n_items": len(videos), "n_expected": n_expected, "videos": found, "checks": row_checks[(row, state)],
                    "teacher_same_samples": teacher_same_samples.get(label), "own_setting": setting is not PAPER_ROW,
                    "scene": (NATIVE if native else "512 squash") if whole else "centre square",
                    **({"native_scene": f"the whole frame at its own aspect, short side {adapter.scene_px} px, a cell per {adapter.cell} px; "
                                        "the teacher on the same scene"} if native else {}),
                    **({"look_guide": record["look_guide"]} if policy in policies.GUIDED else {}),
                    **({"tracker": tracker, "box_policy": {"sigma": policies.BOX_SIGMA, "gaussian_share": policies.BOX_GAUSSIAN_SHARE}} if policy in policies.BOXED else {}),
                    **({"tracker": tracker, "multi_fixation": {"case": policies.multi_case(policy), "per_look": policies.MAX_FIXATIONS, "looks": len(policies.fixation_groups(k))}}
                       if policy in policies.MULTI else {}),
                    "videos_without_objects": empty, "objects_rule": OBJECTS_RULE, "last_frame_scored": LAST_FRAME_SCORED[dataset_task],
                    "n_scored_videos": sum(1 for v in videos if found[v]["objects"]), "n_scored_objects": sum(len(found[v]["objects"]) for v in videos), "ms_per_look": float(np.mean([found[v]["ms_per_look"] for v in videos])), "looks_key": ["tracking", policy, k, view],
                    "cosine": float(np.mean([found[v]["cosine"] for v in videos])) if all(found[v].get("cosine") is not None for v in videos) else None,
                    "mse": float(np.mean([found[v]["mse"] for v in videos])) if all(found[v].get("mse") is not None for v in videos) else None,
                    "mse_stats": stats.record() if stats is not None else None,
                    **({"route": "extracted"} if delivered is not None else {}),
                }
                (folder / "result.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
                summaries.append(summary)
                print(f"{policy} K={k} view {view} {state} {label}: J&F {summary['value']:.1f} (J {summary['j']:.1f}, F {summary['f']:.1f}), {summary['ms_per_look']:.1f} ms per look", flush=True)
    if empty:
        print(f"{len(empty)} of {len(videos)} videos have no object inside the centre square of their first frame and score nothing", flush=True)
    return summaries
