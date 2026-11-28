"""Checks on benchmark outputs while they are still in memory, where no structural test can see the error: a frame slip, swapped
axes, standardised values. Pure numpy, so tests can plant each error. Thresholds rest on 2 videos so far; the cluster sanity sets them."""
from __future__ import annotations

import numpy as np

OFFSETS = (-2, -1, 0, 1, 2)
FOVEA_RADIUS_PX = 160
RAW_FLOOR = 0.2      # DINOv3 ViT-B/16's; each teacher has its own (bench/teachers.py, raw_floor)
# On 450 correct reset outputs of DAVIS val the own frame lost by 0.00066 at worst (videos that barely move); planted one-frame slips lost by
# 0.00112 and 0.0052.
FRAME_TIE = 0.0008


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def frame_cosine(features: np.ndarray, teacher: np.ndarray, delay: int) -> float:
    """Mean cosine of the output at frame t with the teacher at frame t - delay. features, teacher (F, G, G, D)."""
    frames = range(max(delay, 0), len(features) + min(delay, 0))
    return float(np.mean([(_unit(features[t]) * _unit(teacher[t - delay])).sum(-1).mean() for t in frames]))


def reset_alignment(features: np.ndarray, teacher: np.ndarray) -> dict:
    """A reset output describes its own frame, so delay 0 must not lose to delays -1 and +1. On a video that barely moves they tie.
    Keep rows legitimately lag and are not tested."""
    d0, late, early = frame_cosine(features, teacher, 0), frame_cosine(features, teacher, 1), frame_cosine(features, teacher, -1)
    return {"delay_0": d0, "delay_1": late, "delay_minus_1": early, "ok": d0 > max(late, early) - FRAME_TIE}


def raw_space(features: np.ndarray, other: np.ndarray, floor: float = RAW_FLOOR) -> dict:
    """Against a frame of another video, raw features still resemble the teacher through the shared mean; standardised ones do not.
    Another frame of the same video would not tell them apart, because shared content keeps standardised values high too.
    features (F, G, G, D); other (G, G, D), the model's own teacher on another video; floor: that teacher's (teachers.Teacher.raw_floor).
    A native-aspect model's grid follows each video's aspect: other is then taken at the nearest of its cells to each of the output's,
    over positions relative to the scene's sides."""
    rows, cols = features.shape[1:3]
    if other.shape[:2] != (rows, cols):
        other = other[((np.arange(rows) + 0.5) * other.shape[0] / rows).astype(int)][:, ((np.arange(cols) + 0.5) * other.shape[1] / cols).astype(int)]
    value = float((_unit(features) * _unit(other)).sum(-1).mean())
    return {"cosine_other_video": value, "ok": value >= floor, "floor": floor}


def _contrast(change: np.ndarray, x: float, y: float, scene_px) -> float:
    """scene_px: the square scene's side, or (W, H) of a scene that is not square (a native-aspect model's whole image)."""
    rows, cols = change.shape[:2]
    width, height = (scene_px, scene_px) if np.isscalar(scene_px) else scene_px
    yy, xx = np.mgrid[0:rows, 0:cols]
    near = np.hypot((xx + 0.5) * (width / cols) - x, (yy + 0.5) * (height / rows) - y) <= FOVEA_RADIUS_PX
    if not near.any() or near.all():
        return float("nan")
    return float((change[near].mean() - change[~near].mean()) / max(change.mean(), 1e-9))


def look_alignment(features: np.ndarray, fixations: np.ndarray, scene_px) -> dict:
    """The output changes most where the frame's look was. Tests frame offsets -2..2 and swapped axes. A keep output may lag, which shows
    as a negative offset; a positive offset or swapped axes is an error. For keep rows with one random look per frame: with several looks
    per frame the change mixes them all. features (F, G, G, D); fixations (F, 2) pixels (x, y)."""
    change = np.linalg.norm(features[1:] - features[:-1], axis=-1)
    results = {}
    for offset in OFFSETS:
        for swapped in (False, True):
            values = []
            for t in range(1, len(features)):
                i = t + offset
                if 0 <= i < len(fixations):
                    x, y = fixations[i]
                    values.append(_contrast(change[t - 1], y, x, scene_px) if swapped else _contrast(change[t - 1], x, y, scene_px))
            results[(offset, swapped)] = float(np.nanmean(values)) if values else float("nan")
    best = max(results, key=lambda k: -np.inf if np.isnan(results[k]) else results[k])
    return {"contrast_true": results[(0, False)], "best_offset": best[0], "best_swapped": best[1], "ok": best[0] <= 0 and not best[1]}


def verdict(name: str, item: dict, budget: str | None = None, raw_floor: float | None = None) -> bool | None:
    """A stored check's verdict under the current thresholds, from the numbers its job kept. None: the check does not apply to that row.
    raw_floor: the model's teacher's floor for raw_space (teachers.Teacher.raw_floor), which then judges the kept cosine; without it, the
    verdict the job wrote."""
    if name == "raw_space" and raw_floor is not None and "cosine_other_video" in item:
        return item["cosine_other_video"] >= raw_floor
    if name == "reset_alignment":
        return item["delay_0"] > max(item["delay_1"], item["delay_minus_1"]) - FRAME_TIE
    if name == "look_alignment":
        if budget not in (None, "K=1"):
            return None
        return item["best_offset"] <= 0 and not item["best_swapped"]
    return bool(item["ok"])


def first_frames_equal(keep: np.ndarray, reset: np.ndarray) -> dict:
    """keep and reset start from the same state with the same looks, so frame 0 must match exactly."""
    gap = float(np.abs(keep[0] - reset[0]).max())
    return {"largest_gap": gap, "ok": gap == 0.0}
