"""Route 1 of SUBMISSION.md (both routes supported): a submitter extracts the outputs on the benchmark data and hands
over the arrays, and the system scores the columns that need no head trained on the model. What this module fixes is shared by the
protocol files (bench/job/extracted.py writes them on the cluster), by bench add (checks a delivered folder) and by the scoring jobs:
the tasks, their rows, which outputs are stored, and the looks of every row, made by the same keys as a handed-over model's jobs.

A delivered folder holds <folder>/benchmark/<task>/<row>_<state>/features.npy (cls.npy for ImageNet) and index.csv; stills have no
state, so the folder is <row>. NYUv2 also needs every scene mirrored left to right, with its looks mirrored, listed as the scene id
<id>~mirror: the protocol averages a scene and its mirror (DINOv3 App. D.2)."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from . import policies

STILL_READS = (1, 2, 3, 4, 5, 10, 17, 21)     # ADE20K and NYUv2: reads a submitter stores
CLS_READS = tuple(range(1, 22))                # ImageNet: CLS after every glimpse
STATES = ("keep", "reset")
MIRROR = "~mirror"
INDEX_COLUMNS = ["scene_id", "frame", "scene_file", "strategy", "n_glimpses", "fixations_px_xy", "half_sides", "features_file", "scene_index", "count_index"]

# task -> what is stored. kind: video (one read per frame, after its K looks), still (reads at STILL_READS), cls (CLS at CLS_READS).
# key: the first part of the look key the job uses (policies.sequence); grid: the stored side.
TASKS = {
    "davis": {"kind": "video", "dataset": "davis", "key": "tracking", "grid": 32, "scene": "centre square"},
    "davis_whole": {"kind": "video", "dataset": "davis", "key": "tracking", "grid": 32, "scene": "whole image squashed"},
    "ytvos": {"kind": "video", "dataset": "ytvos", "key": "tracking", "grid": 32, "scene": "centre square"},
    "ytvos_whole": {"kind": "video", "dataset": "ytvos", "key": "tracking", "grid": 32, "scene": "whole image squashed"},
    "mose": {"kind": "video", "dataset": "mose", "key": "tracking", "grid": 32, "scene": "centre square"},
    "mose_whole": {"kind": "video", "dataset": "mose", "key": "tracking", "grid": 32, "scene": "whole image squashed"},
    "ssv2": {"kind": "video", "dataset": "ssv2", "key": "ssv2", "grid": 16, "scene": "centre square", "frames": 16},
    "ssv2_whole": {"kind": "video", "dataset": "ssv2", "key": "ssv2", "grid": 16, "scene": "whole image squashed", "frames": 16},
    "ade_square": {"kind": "still", "dataset": "ade", "key": "ade", "grid": 32, "scene": "centre square"},
    "ade": {"kind": "still", "dataset": "ade", "key": "ade", "grid": 32, "scene": "whole image squashed"},
    "nyu": {"kind": "still", "dataset": "nyu", "key": "nyu", "grid": 32, "scene": "centre square", "mirror": True},
    "imagenet": {"kind": "cls", "dataset": "imagenet", "key": "imagenet", "scene": "short side to S, centre crop"},
}


def rows(task: str) -> list[tuple]:
    """The task's rows as its job runs them by default: (policy, K, view) on video, (policy, view) on stills."""
    from .job.run import STILL_POLICIES, VIDEO_U_IID, large_set_rows, tracking_rows

    dataset = TASKS[task]["dataset"]
    if dataset == "davis":
        return tracking_rows(list(range(5)))
    if dataset in ("ytvos", "mose"):
        return large_set_rows(dataset)
    if dataset == "ssv2":
        return [("R-IID", k, 0) for k in (1, 2, 4)] + [("U-IID", k, 0) for k in VIDEO_U_IID["ssv2"]]
    return [(policy, 0) for policy in STILL_POLICIES]


def row_name(task: str, row: tuple) -> str:
    return f"{row[0]}_K{row[1]}_v{row[2]}" if TASKS[task]["kind"] == "video" else f"{row[0]}_v{row[1]}"


def parse_row(task: str, name: str) -> tuple:
    parts = name.split("_")
    if TASKS[task]["kind"] == "video":
        return parts[0], int(parts[1][1:]), int(parts[2][1:])
    return parts[0], int(parts[1][1:])


def looks(task: str, row: tuple, sample: str, frame: int | None = None) -> np.ndarray:
    """The looks the job gives one sample: (K, 3) for one frame of a video, (21, 3) for a still. Same keys as bench/job (the tracking,
    action, segmentation, depth and classification modules)."""
    key = TASKS[task]["key"]
    if TASKS[task]["kind"] == "video":
        policy, k, view = row
        return policies.sequence(policy, k, key, sample, view, frame)
    policy, view = row
    return policies.sequence(policy, CLS_READS[-1], key, sample, view)


def read_index(path: Path) -> list[dict]:
    with open(path, newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == INDEX_COLUMNS, f"{path}: columns {reader.fieldnames}, expected {INDEX_COLUMNS}"
        return list(reader)


def fixations(text: str) -> np.ndarray:
    """'x y;x y;...' -> (n, 2) integer pixels."""
    return np.array([[int(v) for v in pair.split()] for pair in text.split(";") if pair.strip()], dtype=np.int64).reshape(-1, 2)


def expected_fixations(task: str, row: tuple, line: dict, scene_px: int) -> np.ndarray:
    """The fixations an index line must hold under the fixed sequence: a video frame's own K, or a still's first n."""
    sample, mirror = line["scene_id"], False
    if sample.endswith(MIRROR):
        sample, mirror = sample[: -len(MIRROR)], True
    if TASKS[task]["kind"] == "video":
        found = looks(task, row, sample, int(line["frame"]))
    else:
        found = looks(task, row, sample)[: int(line["n_glimpses"])]
    pixels = policies.to_pixels(found, scene_px)
    if mirror:      # the mirrored scene's fixation: x -> S - 1 - x, as the job mirrors (depth.both_ways)
        pixels[..., 0] = scene_px - 1 - pixels[..., 0]
    return pixels


def stored_reads(task: str) -> tuple[int, ...]:
    return CLS_READS if TASKS[task]["kind"] == "cls" else STILL_READS
