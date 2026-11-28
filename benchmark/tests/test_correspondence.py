"""Keypoint correspondence (bench/job/correspondence.py): the scorers on maps whose answer is known."""
from __future__ import annotations

import numpy as np
import torch

from bench.job import correspondence as corr


def test_spair_identical_images_score_everything_and_a_flipped_one_less():
    rng = np.random.default_rng(0)
    maps = torch.tensor(rng.normal(size=(1, 32, 32, 64)), dtype=torch.float32)
    cells = [(3, 5), (20, 7), (31, 31), (12, 18)]
    kps = [[(c + 0.5) / 32, (r + 0.5) / 32] for r, c in cells] + [None]
    pair = {"category": "cat", "kps_a": kps, "kps_b": kps, "scale": 0.5}
    score = corr.SpairScore(None, "cpu")
    score.add(1, [pair], maps, maps)
    value, detail = score.value(1)
    assert value == 100.0 and detail["keypoints"] == 4
    score = corr.SpairScore(None, "cpu")
    score.add(1, [pair], maps, torch.flip(maps, dims=[2]))       # the second image mirrored: matches land on the mirrored cells
    assert score.value(1)[0] < 100.0


def test_spair_keypoints_in_the_padded_square_and_the_centre_square():
    annotation = {"image_width": 400, "image_height": 200, "kps": {"0": [100, 50], "1": None, "2": [250, 100]}}
    assert corr.keypoints(annotation) == [[0.25, 0.125], None, [0.625, 0.25]]
    assert corr.keypoints(annotation, square=True) == [[0.0, 0.25], None, [0.75, 0.5]]      # the square spans x 100..300: x = 100 is inside, at 0
    annotation["kps"]["0"] = [99, 50]
    assert corr.keypoints(annotation, square=True)[0] is None


def test_navi_identical_views_have_no_error(tmp_path):
    rng = np.random.default_rng(1)
    (tmp_path / "xyz").mkdir()
    xyz = np.zeros((3, corr.NAVI_GRID, corr.NAVI_GRID), np.float32)
    xyz[:, 30:100, 20:110] = rng.uniform(0.2, 1.0, (3, 70, 90))      # object points, z > 0
    np.save(tmp_path / "xyz" / "obj__a.npy", xyz)
    np.save(tmp_path / "xyz" / "obj__b.npy", xyz)
    maps = torch.tensor(rng.normal(size=(1, 32, 32, 48)), dtype=torch.float32)
    pair = {"a": "obj/a", "b": "obj/b", "rt": np.eye(4)[:3].tolist()}
    score = corr.NaviScore(tmp_path, "cpu")
    score.add(1, [pair], maps, maps)
    value, detail = score.value(1)
    assert detail["matches"] == corr.NAVI_MATCHES
    assert value > 99.0      # every kept match is the same pixel: no 3D error (the ratio test keeps unique ones)


def test_region_looks_stay_inside_the_region_and_follow_weights():
    from bench import policies

    region = np.zeros((64, 64), bool)
    region[10:20, 40:60] = True
    looks = policies.region_looks("GT-MASK-IID", 200, region, "navi", "obj/a", 0)
    rows, cols = ((looks[:, 0] + 1) / 2 * 64).astype(int), ((looks[:, 1] + 1) / 2 * 64).astype(int)
    assert region[rows, cols].all()
    assert np.array_equal(looks, policies.region_looks("GT-MASK-IID", 200, region, "navi", "obj/a", 0))      # a pure function of its key
    assert np.array_equal(policies.region_looks("Obj-IID", 21, None, "navi", "obj/a", 0), policies.sequence("U-IID", 21, "navi", "obj/a", 0))
    weights = np.zeros((2, 2))
    weights[0, 0], weights[1, 1] = 0.9, 0.1
    looks = policies.region_looks("CTR-IID", 2000, weights, "navi", "obj/a", 0)
    top_left = ((looks[:, 0] < 0) & (looks[:, 1] < 0)).mean()
    assert 0.85 < top_left < 0.95 and not ((looks[:, 0] < 0) & (looks[:, 1] > 0)).any()
