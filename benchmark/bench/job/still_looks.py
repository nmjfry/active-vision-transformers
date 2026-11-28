"""Looks of the policies that are not fixed sequences, on the still-image tasks (ADE20K, NYUv2).

MULTI (Obj-Overlap, Obj-Tile and the other box layouts of policies.box_layout): around the boxes a light detector finds in the image
(tools/detect_still_boxes.py, bench/items/still_boxes/<task>.json: every detection an object, in the detector's order of confidence),
K fixations in looks of policies.MAX_FIXATIONS fixations (one token set each, policies.MULTI_CASE), read once after the K, as a video
frame of K fixations is; one rollout per K in COUNTS, each drawn afresh (policies.box_layout's draws depend on the count). An image
with no box gets U-IID places, as a frame without one does.

Obj (policies.BOXED): a fixed sequence of 21 looks around the same boxes (fixed_looks): policies.box_looks on the image as
on a video's first frame, the first look on the most confident object's box centre, each later one around a box drawn at random
(policies.BOX_GAUSSIAN_SHARE) or else U-IID; an image with no box gets U-IID looks. Obj-MOV needs a moving object, so video only.

GUIDED (EG-C2F): each of the 21 looks chosen from the canvas after the one before through the record's look_guide probe
(policies.EntropyGuidedC2F), read after every look, as the fixed sequences are. A task that scores each scene with its mirror image
(NYUv2's flip averaging) chooses the looks on the scene and gives the mirror their mirror images, as the fixed sequences do.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .. import policies

COUNTS = (1, 2, 4, 8, 16)
BOXES = Path(__file__).resolve().parents[1] / "items" / "still_boxes"      # apart from the trackers' (items/boxes)
_CACHE: dict[str, dict] = {}


def boxes(task: str) -> dict:
    """The detector's boxes of a still task's images (task: "ade" or "nyu"), read once."""
    if task not in _CACHE:
        path = BOXES / f"{task}.json"
        if not path.exists():
            raise SystemExit(f"{', '.join(policies.MULTI)} on {task}: no detector boxes ({path}; tools/detect_still_boxes.py makes them)")
        _CACHE[task] = json.loads(path.read_text())
    return _CACHE[task]


def described(task: str) -> dict:
    """What a result records of the boxes (site.conditions names them)."""
    found = boxes(task)
    return {key: found[key] for key in ("detector", "weights_sha256", "ultralytics", "imgsz", "agnostic_nms", "objects_rule", "mean_objects", "images_without_boxes") if key in found}


def multi_looks(policy: str, count: int, task: str, names: list[str], view: int) -> np.ndarray:
    """(B, count, 3) fixations of a MULTI policy on each named image: policies.box_layout on the image's boxes, keyed by the task, the
    image's name and the view as the fixed sequences are."""
    found = boxes(task)["images"]
    return np.stack([policies.box_layout(count, dict(enumerate(found.get(name) or [])), 0, task, name, view, policy=policy) for name in names])


def fixed_looks(policy: str, count: int, task: str, key: str, name: str, view: int) -> np.ndarray:
    """(count, 3) looks of a fixed sequence on one still image, keyed by (key, name, view) as policies.sequence keys them: the sequence,
    or for Obj policies.box_looks on the detector's boxes of the image (task: the boxes' file), frame 0 and no mover."""
    if policy not in policies.BOXED:
        return policies.sequence(policy, count, key, name, view)
    if policy != "Obj":
        raise SystemExit(f"{policy} follows the object that moves most: a video policy")
    found = boxes(task)["images"]
    return policies.box_looks(policy, count, dict(enumerate(found.get(name) or [])), None, 0, key, name, view)


def multi_rollout(adapter, scenes, places: np.ndarray, case: str = policies.MULTI_CASE):
    """One state after the K fixations of places (B, K, 2), MAX_FIXATIONS a look, each look one token set of the case (the policy's,
    policies.multi_case). Returns the state and the seconds the looks took."""
    state, began = adapter.start(len(scenes)), time.perf_counter()
    for group in policies.fixation_groups(places.shape[1]):
        state = adapter.look_multi(state, scenes, places[:, group], case)
    return state, time.perf_counter() - began


def mirrored(places: np.ndarray, width: int) -> np.ndarray:
    """The looks of each scene's mirror image (x to width - 1 - x)."""
    flipped = places.copy()
    flipped[..., 0] = width - 1 - flipped[..., 0]
    return flipped


def guided_rollout(adapter, scenes, count: int, on_look, size=None, mirror: bool = False) -> float:
    """count looks of EG-C2F on scenes (B, 3, H, W), each chosen from the canvas the look before left; on_look(g, state) after look g
    (0-based). mirror: scenes are B/2 scenes then their mirror images, and only the scenes choose (the mirrors get the mirror images).
    Returns the seconds the looks and their choices took."""
    choosing = len(scenes) // 2 if mirror else len(scenes)
    guides = [policies.EntropyGuidedC2F(count, adapter.grid) for _ in range(choosing)]
    kept, adapter.keep_canvas = adapter.keep_canvas, True        # the guide reads the canvas after every look
    state, spent = adapter.start(len(scenes)), 0.0
    try:
        for g in range(count):
            began = time.perf_counter()
            entropy = None
            if guides[0].needs_entropy(g):
                entropy = policies.predictive_entropy(adapter.guide_logits(adapter.canvas(state)))[:choosing]
            looks = np.asarray([guide.look(g, None if entropy is None else entropy[b]) for b, guide in enumerate(guides)], np.float32)[:, None]
            places = adapter.places(looks, size)
            if mirror:
                places = np.concatenate([places, mirrored(places, scenes.shape[-1])])
            state = adapter.look(state, scenes, places[:, 0])
            spent += time.perf_counter() - began
            on_look(g, state)
    finally:
        adapter.keep_canvas = kept
    return spent
