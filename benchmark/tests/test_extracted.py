"""SUBMISSION.md section 1: arrays a submitter extracted are checked against the fixed looks and scored by the same code as a
handed-over model's outputs. Synthetic DAVIS-like data; nothing here reaches a network."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from bench import extraction, policies, validate
from bench.job import tracking
from bench.job.extracted import Delivered, ExtractedAdapter

S = 64
RECORD = {"model_id": "x@1~a", "scene_px": S, "output_grid": 32, "look_kind": "fixation", "train_policy_names": ["U-IID"]}
FRAMES = 4


def davis_like(root: Path) -> None:
    for t in range(FRAMES):
        (root / "JPEGImages/480p/cow").mkdir(parents=True, exist_ok=True)
        (root / "Annotations/480p/cow").mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((48, 80, 3), 100, np.uint8)).save(root / "JPEGImages/480p/cow" / f"{t:05d}.jpg")
        mask = np.zeros((48, 80), np.uint8)
        mask[10:30, 30:50] = 1
        Image.fromarray(mask, mode="P").save(root / "Annotations/480p/cow" / f"{t:05d}.png")


def deliver(folder: Path, task: str, row: tuple, state: str, features: np.ndarray, wrong_look: bool = False) -> None:
    here = folder / "benchmark" / task / f"{extraction.row_name(task, row)}_{state}"
    here.mkdir(parents=True)
    np.save(here / "features.npy", features.astype(np.float16))
    with open(here / "index.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(extraction.INDEX_COLUMNS)
        for t in range(FRAMES):
            pixels = policies.to_pixels(extraction.looks(task, row, "cow", t), S)
            if wrong_look and t == 2:
                pixels = pixels + 1
            writer.writerow(["cow", t, f"cow/{t:05d}.jpg", row[0], row[1], ";".join(f"{x} {y}" for x, y in pixels), "", "features.npy", t, 0])


def test_extracted_tracking_is_scored_like_a_models_outputs(tmp_path, monkeypatch):
    import sys
    import types

    metrics = types.ModuleType("davis2017.metrics")      # the official measures live on the cluster; any J and F will do here
    metrics.db_eval_iou = lambda truth, prediction, void=None: np.array([float((truth & prediction).sum()) / max(float((truth | prediction).sum()), 1.0) for truth, prediction in zip(truth, prediction)])
    metrics.db_eval_boundary = lambda truth, prediction, void=None: metrics.db_eval_iou(truth, prediction)
    monkeypatch.setitem(sys.modules, "davis2017", types.ModuleType("davis2017"))
    monkeypatch.setitem(sys.modules, "davis2017.metrics", metrics)
    class Boundaries:      # tracking.BoundaryTruth reads the official boundary code: F through the stub above instead
        def __init__(self, truth, bound_th=0.008):
            self.truth = truth

        def f(self, object_id, first, prediction):
            return metrics.db_eval_boundary(self.truth[first:first + len(prediction)] == object_id, prediction).astype(float)

    monkeypatch.setattr(tracking, "BoundaryTruth", Boundaries)
    root, folder, out = tmp_path / "DAVIS", tmp_path / "sub", tmp_path / "out"
    davis_like(root)
    row = ("U-IID", 1, 0)
    rng = np.random.default_rng(0)
    features = rng.normal(size=(FRAMES, 1, 32, 32, 768))
    for state in extraction.STATES:
        deliver(folder, "davis", row, state, features)
    found = tracking.run(ExtractedAdapter(RECORD), RECORD, root, out, ["cow"], [row], None, 1, "cpu", task="davis", delivered=Delivered(folder, "davis", S))
    assert {r["state"] for r in found} == {"keep", "reset"} and all(r["route"] == "extracted" and r["n_items"] == 1 for r in found)
    assert (out / "U-IID_K1_v0_keep" / "result.json").exists()


def test_an_extracted_look_off_the_fixed_sequence_is_refused(tmp_path):
    folder = tmp_path / "sub"
    row = ("U-IID", 1, 0)
    deliver(folder, "davis", row, "keep", np.zeros((FRAMES, 1, 32, 32, 768)), wrong_look=True)
    with pytest.raises(AssertionError, match="looked elsewhere"):
        Delivered(folder, "davis", S).video(row, "keep", "cow", FRAMES)
    checks = validate.validate_extracted(folder, RECORD, validate.array_headers(folder))
    failed = {c.name for c in validate.failed(checks)}
    assert "davis/U-IID_K1_v0_keep: looks" in failed and "davis: rows" in failed      # one row of twenty, one state of two


def test_nyu_mirrors_flip_the_fixation_in_pixels():
    line = {"scene_id": f"room{extraction.MIRROR}", "frame": "", "n_glimpses": "3"}
    plain = extraction.expected_fixations("nyu", ("C2F", 0), {**line, "scene_id": "room"}, S)
    mirror = extraction.expected_fixations("nyu", ("C2F", 0), line, S)
    assert np.array_equal(mirror[:, 0], S - 1 - plain[:, 0]) and np.array_equal(mirror[:, 1], plain[:, 1])
