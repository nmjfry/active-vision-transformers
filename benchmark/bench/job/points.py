"""Point tracking: TAP-Vid-DAVIS (Doersch et al., "TAP-Vid: A Benchmark for Tracking Any Point in a Video", NeurIPS 2022 Datasets and
Benchmarks), 650 point tracks on the 30 videos of DAVIS 2017 val (bench/items/tapvid_davis.json, tools/make_tapvid_items.py), scored
without a head: each point's feature on its query frame is matched to every later frame.

Queries and measures are TAP-Vid's "query first" setting: a track's query is the first frame it is visible on, the frames after it are
scored, at 256 x 256 px of the scored scene, by TAP-Vid's measures (compute_tapvid_metrics of google-deepmind/tapnet), per video and then
averaged over the videos:
- < delta^x_avg, the table's value: of the visible points, the share predicted within 1, 2, 4, 8 and 16 px, averaged over the thresholds;
- occlusion accuracy (OA): the share of points whose predicted occlusion is right;
- average Jaccard (AJ): per threshold, true positives (visible, predicted visible and within it) over the visible points and the false
  positives (predicted visible where occluded or not within it), averaged over the thresholds.

The tracker is the nearest neighbour of the frozen-feature baselines (DINO-Tracker's and DIFT's): the features are made unit length per
cell, the query's feature is read bilinearly at the query point of its frame, and on every frame the cell of the highest cosine
similarity is the match, moved within its cell by a parabola through the similarities of that cell and its two neighbours on each axis
(no parameter to set). A point is predicted occluded where its match does not lead back: the feature read at the match finds, by the
same rule on the query frame, a place more than CYCLE_PX px (one cell of a 32 x 32 grid at 256 px) from the query point.

The scenes are DAVIS's: the centre square of each frame (task tapvid; a point outside the square counts as occluded there, and a track
never visible inside it is not scored), or the whole frame squashed into the model's square scene (tapvid_whole), TAP-Vid's own scene,
which resizes every frame to 256 x 256 whatever its aspect. A native-aspect model gets the whole frame at its own aspect, and its
points are scored at 256 x 256 all the same. The model runs as on the DAVIS task (tracking.rollout: K looks a frame, the memory carried
or reset each frame); the teacher reads each frame at 512 px (tracking.teacher_features)."""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from .. import policies
from . import tracking
from .adapter import Adapter, centre_box

ITEMS = Path(__file__).resolve().parents[1] / "items" / "tapvid_davis.json"
DATASET_NAME = "TAP-Vid-DAVIS (DAVIS 2017 val, 30 videos), queries at each track's first visible frame"
THRESHOLDS = (1, 2, 4, 8, 16)       # px at EVAL_PX
EVAL_PX = 256
CYCLE_PX = 8.0
TRACKER = (f"nearest neighbour to the query feature, cosine, parabolic sub-cell peak; occluded where the match leads back more than "
           f"{CYCLE_PX:g} px from the query")
STATES = ("keep", "reset")
_TRACKS: dict = {}


def tracks() -> dict:
    """The tracks of every video (bench/items/tapvid_davis.json), read once."""
    if not _TRACKS:
        _TRACKS.update(json.loads(ITEMS.read_text())["videos"])
    return _TRACKS


def default_rows() -> list[tuple[str, int, int]]:
    """R-IID and U-IID at K = 1 to 16, view 0, as on YouTube-VOS and MOSE."""
    return [(policy, k, 0) for policy in ("R-IID", "U-IID") for k in (1, 2, 4, 8, 16)]


def scene_tracks(item: dict, whole: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The tracks in the scored scene: positions (N, T, 2) as (x, y) in [0, 1] of its width and height, occluded (N, T), which of the
    video's tracks they are, and each one's query frame (its first visible frame). On the centre square a point outside it is occluded,
    and a track never visible in it is left out."""
    points = np.asarray(item["points"], np.float64)
    occluded = np.array([[c == "1" for c in track] for track in item["occluded"]], dtype=bool)
    if whole:
        uv = points.copy()
    else:
        width, height = item["size"]
        left, top, right, _ = centre_box(width, height)
        side = right - left
        uv = np.stack([(points[..., 0] * width - left) / side, (points[..., 1] * height - top) / side], -1)
        occluded = occluded | ~((uv >= 0) & (uv <= 1)).all(-1)
    kept = np.flatnonzero((~occluded).any(1))
    return uv[kept], occluded[kept], kept, np.argmax(~occluded[kept], 1)


def sample(planes: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
    """Bilinear reads of planes (B, D, R, C) at uv (B, N, 2), (x, y) in [0, 1] with cell centres at (j + 0.5) / C: (B, N, D)."""
    grid = (uv * 2 - 1)[:, :, None, :].to(planes.dtype)
    return F.grid_sample(planes, grid, mode="bilinear", align_corners=False, padding_mode="border")[..., 0].transpose(1, 2)


def peak(similarity: torch.Tensor) -> torch.Tensor:
    """(..., R, C) -> (..., 2): the cell of the highest value, moved on each axis to the top of the parabola through it and its two
    neighbours (at most half a cell; none at the border or where the three values do not bend down), as (x, y) in [0, 1]."""
    rows, cols = similarity.shape[-2:]
    flat = similarity.flatten(-2)
    index = flat.argmax(-1)
    i, j = index // cols, index % cols
    at = lambda r, c: flat.gather(-1, (r * cols + c).unsqueeze(-1)).squeeze(-1)  # noqa: E731
    centre = at(i, j)

    def shift(low: torch.Tensor, high: torch.Tensor, inner: torch.Tensor) -> torch.Tensor:
        bend = low - 2 * centre + high
        ok = inner & (bend < 0)
        return torch.where(ok, (0.5 * (low - high) / torch.where(ok, bend, -torch.ones_like(bend))).clamp(-0.5, 0.5), torch.zeros_like(bend))

    dx = shift(at(i, (j - 1).clamp(min=0)), at(i, (j + 1).clamp(max=cols - 1)), (j > 0) & (j < cols - 1))
    dy = shift(at((i - 1).clamp(min=0), j), at((i + 1).clamp(max=rows - 1), j), (i > 0) & (i < rows - 1))
    return torch.stack([(j + 0.5 + dx) / cols, (i + 0.5 + dy) / rows], -1)


@torch.no_grad()
def predict(features, uv: np.ndarray, query: np.ndarray, device: str = "cpu") -> tuple[np.ndarray, np.ndarray]:
    """features (T, R, C, D) of one video, the tracks' positions (N, T, 2) and query frames (N,): predicted positions (N, T, 2) in [0, 1]
    and predicted occlusion (N, T) by the module's tracker."""
    maps = F.normalize(torch.as_tensor(np.asarray(features), device=device).float(), dim=-1)        # (T, R, C, D)
    planes = maps.permute(0, 3, 1, 2)                                                                # (T, D, R, C)
    q = torch.as_tensor(query, device=device, dtype=torch.long)
    q_uv = torch.as_tensor(uv[np.arange(len(query)), query], device=device, dtype=torch.float32)     # (N, 2)
    wanted = F.normalize(sample(planes[q], q_uv[:, None])[:, 0], dim=-1)                              # (N, D)
    found = peak(torch.einsum("nd,trcd->ntrc", wanted, maps))                                        # (N, T, 2)
    back = F.normalize(sample(planes, found.transpose(0, 1).contiguous()), dim=-1).transpose(0, 1)   # (N, T, D)
    returned = peak(torch.einsum("ntd,nrcd->ntrc", back, maps[q]))                                   # (N, T, 2)
    occluded = ((returned - q_uv[:, None]) * EVAL_PX).norm(dim=-1) > CYCLE_PX
    return found.cpu().numpy().astype(np.float64), occluded.cpu().numpy()


def tapvid_metrics(query: np.ndarray, occluded: np.ndarray, truth: np.ndarray, predicted_occluded: np.ndarray, predicted: np.ndarray) -> dict:
    """TAP-Vid's measures of one video in "query first" mode (tapnet compute_tapvid_metrics, frames after each query frame), as
    fractions: positions in px at EVAL_PX, (N, T, 2); occlusion (N, T)."""
    evaluation = np.arange(occluded.shape[1])[None, :] > query[:, None]
    visible, shown = ~occluded, ~predicted_occluded
    scored = int((visible & evaluation).sum())
    out = {"oa": float((np.equal(predicted_occluded, occluded) & evaluation).sum() / max(int(evaluation.sum()), 1)), "within": {}, "jaccard": {},
           "visible_scored": scored}
    for threshold in THRESHOLDS:
        within = ((predicted - truth) ** 2).sum(-1) < threshold ** 2
        correct = within & visible
        false_positive = ((~visible & shown) | (~within & shown)) & evaluation
        out["within"][str(threshold)] = float((correct & evaluation).sum() / max(scored, 1))
        out["jaccard"][str(threshold)] = float((correct & shown & evaluation).sum() / max(scored + int(false_positive.sum()), 1))
    out["delta_avg"] = float(np.mean(list(out["within"].values())))
    out["aj"] = float(np.mean(list(out["jaccard"].values())))
    return out


def score(features, uv: np.ndarray, occluded: np.ndarray, query: np.ndarray, device: str) -> dict:
    predicted, predicted_occluded = predict(features, uv, query, device)
    return tapvid_metrics(query, occluded, uv * EVAL_PX, predicted_occluded, predicted * EVAL_PX)


def process_video(adapter: Adapter, teacher, root: Path, videos: list[str], number: int, rows: list, device: str, whole: bool) -> dict:
    """One video: the teacher's score, then every row's rollouts (memory carried and reset; tracking.video_rollouts), each scored and dropped."""
    video = videos[number]
    item = tracks()[video]
    frames, _ = tracking.video_files(root, video, "davis")
    assert len(frames) == item["frames"], f"{video}: {len(frames)} DAVIS frames, {item['frames']} in the tracks"
    uv, occluded, kept, query = scene_tracks(item, whole)
    native = adapter.native_size if whole and getattr(adapter, "native", False) else None
    found = {"video": video, "tracks": len(kept), "teacher": None, "items": {}}
    teacher_video = None
    if teacher is not None:
        teacher_video = tracking.teacher_features(teacher, frames, device, native)
        found["teacher"] = score(teacher_video, uv, occluded, query, device)
    scenes = tracking.video_scenes(adapter, frames)      # read once for every rollout
    for batch in tracking.row_batches(rows, len(frames), adapter.grid):      # rows of one K a batch, as tracking.process_video
        outputs = tracking.video_rollouts(adapter, frames, scenes, batch, video, STATES)
        for row in batch:
            for state in STATES:
                features, _, ms = outputs[row].pop(state)
                features = np.asarray(features, dtype=np.float32)
                measured = score(features, uv, occluded, query, device)
                measured["ms_per_look"] = ms
                measured["cosine"] = tracking.mean_cosine(features, teacher_video) if teacher_video is not None else None
                found["items"][(row, state)] = measured
    return found


def _worker_video(number: int) -> dict:
    w = tracking._WORKER
    began = time.perf_counter()
    found = process_video(w["adapter"], w["teacher"], w["root"], w["videos"], number, w["rows"], w["device"], w["whole"])
    found["seconds"] = time.perf_counter() - began
    return found


def parallel_videos(model_folder: str, record: dict, root: Path, videos: list[str], rows: list, device: str, whole: bool, with_teacher: bool, workers: int) -> list[dict]:
    """process_video for every video in worker processes on the GPU (tracking._worker_start loads each one's model and teacher), longest
    video first. A pool whose worker dies hands what is left to a smaller pool, as tracking.parallel_videos does."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from concurrent.futures.process import BrokenProcessPool

    order = sorted(range(len(videos)), key=lambda n: -tracks()[videos[n]]["frames"])
    job = {"root": root, "videos": videos, "rows": rows, "dataset_task": "davis", "whole": whole}
    found, remaining, size, began = [], list(order), min(workers, len(order)), time.perf_counter()
    while remaining:
        try:
            with ProcessPoolExecutor(size, mp_context=multiprocessing.get_context("spawn"), initializer=tracking._worker_start,
                                     initargs=(model_folder, record, device, whole, with_teacher, job)) as pool:
                futures = {pool.submit(_worker_video, number): number for number in remaining}
                for future in as_completed(futures):
                    item = future.result()
                    found.append(item)
                    remaining.remove(futures[future])
                    if len(found) % 5 == 0 or len(found) == len(videos):
                        print(f"{len(found)}/{len(videos)} videos, {time.perf_counter() - began:.0f} s (last {item['seconds']:.0f} s)", flush=True)
        except BrokenProcessPool:
            size = max(1, size * 3 // 4)
            print(f"a worker died ({len(remaining)} videos left); a new pool of {size} workers takes them", flush=True)
    by_video = {item["video"]: item for item in found}
    return [by_video[video] for video in videos]


def mean_of(per_video: dict[str, dict]) -> dict:
    """TAP-Vid's dataset score: each measure averaged over the videos."""
    items = list(per_video.values())
    return {"delta_avg": float(np.mean([m["delta_avg"] for m in items])), "aj": float(np.mean([m["aj"] for m in items])), "oa": float(np.mean([m["oa"] for m in items])),
            "within": {t: float(np.mean([m["within"][t] for m in items])) for t in items[0]["within"]},
            "jaccard": {t: float(np.mean([m["jaccard"][t] for m in items])) for t in items[0]["jaccard"]}}


def run(adapter: Adapter, record: dict, root: Path, out: Path, videos: list[str], rows: list[tuple[str, int, int]], teacher, n_expected: int, device: str,
        whole: bool = False, workers: int = 1, model_folder: str = "") -> list[dict]:
    """rows: (policy, K, view), each run with the memory carried (keep) and reset on the same looks. Writes one result per row and state."""
    tracking.WHOLE, tracking.DATASET = whole, "davis"
    boxed = sorted({row[0] for row in rows if row[0] in policies.BOXED + policies.MULTI})
    if boxed and whole:
        raise SystemExit(f"{', '.join(boxed)}: the tracker's boxes are of the centre square")
    guided = sorted({row[0] for row in rows if row[0] in policies.GUIDED})
    if guided and not (record.get("look_guide") or {}).get("probe"):
        raise SystemExit(f"{', '.join(guided)}: the record declares no look_guide probe for the policy to read")
    tracker = {k: v for k, v in tracking.tracker_boxes("davis").items() if k != "videos"} if boxed else None
    task = "tapvid_whole" if whole else "tapvid"
    native = whole and getattr(adapter, "native", False)
    began = time.perf_counter()
    if workers > 1 and model_folder and len(videos) > 1:
        done = parallel_videos(model_folder, record, root, videos, rows, device, whole, teacher is not None, workers)
        timing = tracking.timed_looks(adapter, root, videos[0], rows, "davis")      # the GPU to itself (tracking.timed_looks)
        for item in done:
            for key, measured in item["items"].items():
                measured["ms_per_look"] = timing[key]
    else:
        done = []
        for number in range(len(videos)):
            done.append(process_video(adapter, teacher, root, videos, number, rows, device, whole))
            if (number + 1) % 5 == 0 or number + 1 == len(videos):
                print(f"{number + 1}/{len(videos)} videos, {time.perf_counter() - began:.0f} s", flush=True)
        timing = tracking.timed_looks(adapter, root, videos[0], rows, "davis")      # a batch's own time covers several rows a look
        for item in done:
            for key, measured in item["items"].items():
                measured["ms_per_look"] = timing[key]
    teacher_found = {item["video"]: item["teacher"] for item in done if item["teacher"] is not None}
    teacher_mean = mean_of(teacher_found) if len(teacher_found) == len(done) and done else None
    if teacher_mean:
        print(f"teacher: <delta>avg {100 * teacher_mean['delta_avg']:.1f}, AJ {100 * teacher_mean['aj']:.1f}, OA {100 * teacher_mean['oa']:.1f} on {len(done)} videos", flush=True)
    summaries = []
    for row in rows:
        policy, k, view = row
        for state in STATES:
            per_video = {item["video"]: item["items"][(row, state)] for item in done}
            mean = mean_of(per_video)
            summary = {
                "task": task, "dataset": DATASET_NAME, "policy": policy, "budget": f"K={k}", "view": view, "state": state, "head": TRACKER,
                "value": 100 * mean["delta_avg"], "metric": "<delta>avg", "aj": 100 * mean["aj"], "oa": 100 * mean["oa"],
                "within": {t: 100 * v for t, v in mean["within"].items()}, "jaccard": {t: 100 * v for t, v in mean["jaccard"].items()},
                "n_items": len(videos), "n_expected": n_expected, "n_tracks": int(sum(item["tracks"] for item in done)),
                "videos": {video: {key: value for key, value in measured.items() if key not in ("ms_per_look", "cosine")} for video, measured in per_video.items()},
                "item_parts": {video: [100 * measured["delta_avg"], 1] for video, measured in per_video.items()},
                "teacher_same_samples": 100 * teacher_mean["delta_avg"] if teacher_mean else None,
                "teacher_aj": 100 * teacher_mean["aj"] if teacher_mean else None, "teacher_oa": 100 * teacher_mean["oa"] if teacher_mean else None,
                "scene": (tracking.NATIVE if native else "512 squash") if whole else "centre square", "eval_px": EVAL_PX, "thresholds_px": list(THRESHOLDS),
                "query_mode": "first", "ms_per_look": float(np.mean([m["ms_per_look"] for m in per_video.values()])), "looks_key": ["tracking", policy, k, view],
                "cosine": float(np.mean([m["cosine"] for m in per_video.values()])) if all(m.get("cosine") is not None for m in per_video.values()) else None,
                **({"native_scene": f"the whole frame at its own aspect, short side {adapter.scene_px} px, a cell per {adapter.cell} px; the teacher on "
                                    "the same scene; points scored at 256 x 256"} if native else {}),
                **({"look_guide": record["look_guide"]} if policy in policies.GUIDED else {}),
                **({"tracker": tracker, "box_policy": {"sigma": policies.BOX_SIGMA, "gaussian_share": policies.BOX_GAUSSIAN_SHARE}} if policy in policies.BOXED else {}),
                **({"tracker": tracker, "multi_fixation": {"case": policies.multi_case(policy), "per_look": policies.MAX_FIXATIONS, "looks": len(policies.fixation_groups(k))}}
                   if policy in policies.MULTI else {}),
            }
            folder = out / f"{policy}_K{k}_v{view}_{state}"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "result.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
            summaries.append(summary)
            print(f"{task} {policy} K={k} view {view} {state}: <delta>avg {summary['value']:.1f}, AJ {summary['aj']:.1f}, OA {summary['oa']:.1f}, "
                  f"{summary['ms_per_look']:.1f} ms per look", flush=True)
    return summaries
