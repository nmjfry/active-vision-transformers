"""tracking.BoundaryTruth (the truth's half of F kept per video) gives davis2017's db_eval_boundary values exactly."""
import numpy as np
import pytest

metrics = pytest.importorskip("davis2017.metrics")
pytest.importorskip("cv2")
pytest.importorskip("skimage")

from bench.job import tracking


def blobs(rng, frames, height, width, count):
    """Label maps with a few ellipses of random size and place (0 = background), some frames left empty."""
    yy, xx = np.mgrid[:height, :width]
    maps = np.zeros((frames, height, width), np.uint8)
    for t in range(frames):
        if rng.random() < 0.15:
            continue
        for label in range(1, count + 1):
            if rng.random() < 0.2:
                continue
            cy, cx = rng.uniform(0, height), rng.uniform(0, width)
            ry, rx = rng.uniform(2, height / 3), rng.uniform(2, width / 3)
            maps[t][((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1] = label
    return maps


@pytest.mark.parametrize("shape", [(48, 64), (97, 97), (120, 200)])
def test_boundary_truth_equals_db_eval_boundary(shape):
    rng = np.random.default_rng(0)
    truth = blobs(rng, 12, *shape, 3)
    kept = tracking.BoundaryTruth(truth)
    for trial in range(3):
        labels = blobs(rng, 12, *shape, 3)
        for object_id in (1, 2, 3):
            for first in (0, 4):
                gt, pred = truth[first:] == object_id, labels[first:] == object_id
                expected = metrics.db_eval_boundary(gt, pred)
                got = kept.f(object_id, first, pred)
                assert got.dtype == expected.dtype and np.array_equal(got, expected), (shape, trial, object_id, first)


def test_boundary_truth_empty_masks():
    truth = np.zeros((3, 40, 40), np.uint8)
    truth[1, 10:20, 10:20] = 1
    kept = tracking.BoundaryTruth(truth)
    for pred in (np.zeros((3, 40, 40), bool), truth == 1, np.ones((3, 40, 40), bool)):
        assert np.array_equal(kept.f(1, 0, pred), metrics.db_eval_boundary(truth == 1, pred))
