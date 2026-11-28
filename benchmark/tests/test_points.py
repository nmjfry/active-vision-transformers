"""TAP-Vid-DAVIS (bench/job/points.py): the measures against TAP-Vid's own code, the tracker on features whose answer is known, and the
centre-square rule."""
from __future__ import annotations

import numpy as np
import torch

from bench.job import points


def tapnet_metrics(query_points, gt_occluded, gt_tracks, pred_occluded, pred_tracks):
    """google-deepmind/tapnet's compute_tapvid_metrics in "first" mode (Apache License 2.0), shapes [b, n, t] and [b, n, t, 2], as the
    reference the benchmark's version must equal."""
    metrics = {}
    eye = np.eye(gt_tracks.shape[2], dtype=np.int32)
    query_frame_to_eval_frames = np.cumsum(eye, axis=1) - eye
    query_frame = np.round(query_points[..., 0]).astype(np.int32)
    evaluation_points = query_frame_to_eval_frames[query_frame] > 0
    metrics["occlusion_accuracy"] = np.sum(np.equal(pred_occluded, gt_occluded) & evaluation_points, axis=(1, 2)) / np.sum(evaluation_points)
    visible = np.logical_not(gt_occluded)
    pred_visible = np.logical_not(pred_occluded)
    all_frac_within, all_jaccard = [], []
    for thresh in [1, 2, 4, 8, 16]:
        within_dist = np.sum(np.square(pred_tracks - gt_tracks), axis=-1) < np.square(thresh)
        is_correct = np.logical_and(within_dist, visible)
        count_correct = np.sum(is_correct & evaluation_points, axis=(1, 2))
        count_visible_points = np.sum(visible & evaluation_points, axis=(1, 2))
        all_frac_within.append(count_correct / count_visible_points)
        true_positives = np.sum(is_correct & pred_visible & evaluation_points, axis=(1, 2))
        gt_positives = np.sum(visible & evaluation_points, axis=(1, 2))
        false_positives = (~visible) & pred_visible
        false_positives = false_positives | ((~within_dist) & pred_visible)
        false_positives = np.sum(false_positives & evaluation_points, axis=(1, 2))
        all_jaccard.append(true_positives / (gt_positives + false_positives))
    metrics["average_jaccard"] = np.mean(np.stack(all_jaccard, axis=1), axis=1)
    metrics["average_pts_within_thresh"] = np.mean(np.stack(all_frac_within, axis=1), axis=1)
    return metrics


def test_metrics_equal_tapnet():
    rng = np.random.default_rng(0)
    n, t = 12, 30
    occluded = rng.random((n, t)) < 0.3
    query = np.array([np.flatnonzero(~row)[0] for row in occluded])
    truth = rng.uniform(0, 256, (n, t, 2))
    predicted = truth + rng.normal(0, 6, (n, t, 2))
    predicted_occluded = rng.random((n, t)) < 0.25
    ours = points.tapvid_metrics(query, occluded, truth, predicted_occluded, predicted)
    query_points = np.stack([query, np.zeros(n), np.zeros(n)], -1)[None]
    theirs = tapnet_metrics(query_points, occluded[None], truth[None], predicted_occluded[None], predicted[None])
    assert np.isclose(ours["delta_avg"], theirs["average_pts_within_thresh"][0])
    assert np.isclose(ours["aj"], theirs["average_jaccard"][0])
    assert np.isclose(ours["oa"], theirs["occlusion_accuracy"][0])


def test_peak_finds_a_point_between_cells():
    rows = cols = 32
    target = (0.4137, 0.6021)      # (x, y) in [0, 1]
    ys, xs = np.meshgrid((np.arange(rows) + 0.5) / rows, (np.arange(cols) + 0.5) / cols, indexing="ij")
    similarity = torch.tensor(np.exp(-((xs - target[0]) ** 2 + (ys - target[1]) ** 2) / (2 * (1.5 / cols) ** 2)))
    found = points.peak(similarity[None]).numpy()[0]
    assert abs(found[0] - target[0]) * 256 < 1.0 and abs(found[1] - target[1]) * 256 < 1.0      # within 1 px at 256, a cell is 8


def test_tracker_follows_a_shifted_map_and_marks_a_lost_point():
    rng = np.random.default_rng(1)
    rows = cols = 16
    base = rng.normal(size=(rows + 8, cols + 8, 32))
    frames = np.stack([base[2 + s:2 + s + rows, 2:2 + cols] for s in range(4)])        # frame s: the scene moved up by s cells
    uv = np.zeros((1, 4, 2))
    for s in range(4):
        uv[0, s] = ((5 + 0.5) / cols, (9 - s + 0.5) / rows)
    found, occluded = points.predict(frames, uv, np.array([0]))
    assert np.allclose(found[0], uv[0], atol=0.5 / rows)
    assert not occluded[0].any()
    frames[2] = rng.normal(size=frames[2].shape)        # frame 2 shows something else: the match leads back elsewhere
    _, occluded = points.predict(frames, uv, np.array([0]))
    assert occluded[0, 2]


def test_centre_square_drops_points_outside_it():
    item = {"size": [200, 100], "points": [[[0.5, 0.5], [0.1, 0.5]], [[0.05, 0.5], [0.06, 0.5]]], "occluded": ["00", "00"]}
    uv, occluded, kept, query = points.scene_tracks(item, whole=False)
    assert kept.tolist() == [0]                   # the second track never enters the square (x 50..150 of 200)
    assert occluded[0].tolist() == [False, True]  # x = 20 px lies left of the square on the second frame
    assert np.allclose(uv[0, 0], [0.5, 0.5]) and query.tolist() == [0]
    uv, occluded, kept, _ = points.scene_tracks(item, whole=True)
    assert kept.tolist() == [0, 1] and not occluded.any()
