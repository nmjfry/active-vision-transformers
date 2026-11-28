"""C-Gaussian (policies.CTR-IID), Obj on still images (still_looks.fixed_looks) and EG-C2F through a model's own ADE20K canvas
probe (bench/job/run.py --guide-probe, Adapter.guide_logits)."""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from bench import policies
from bench.job import still_looks

BOXES = {"task": "ade", "detector": "yolo11n.pt", "mean_objects": 1.5, "images_without_boxes": 1,
         "images": {"one": [[0.1, 0.2, 0.3, 0.6]], "two": [[0.5, 0.5, 0.7, 0.9], [0.0, 0.0, 0.2, 0.2]], "none": []}}


@pytest.fixture
def boxes(monkeypatch):
    monkeypatch.setitem(still_looks._CACHE, "ade", BOXES)
    return BOXES


def test_centre_gaussian_inside_and_keyed():
    looks = policies.sequence("CTR-IID", 21, "ade", "x", 0)
    assert looks.shape == (21, 3) and np.all(np.abs(looks[:, :2]) <= 1) and np.all((looks[:, 2] > 0) & (looks[:, 2] <= 1))
    assert np.array_equal(looks, policies.sequence("CTR-IID", 21, "ade", "x", 0))          # a pure function of its key
    assert not np.array_equal(looks, policies.sequence("CTR-IID", 21, "ade", "y", 0))


def test_centre_gaussian_spread():
    centres = np.concatenate([policies.sequence("CTR-IID", 16, "ade", str(i), 0)[:, :2] for i in range(500)])
    shares = (centres + 1) / 2                                    # [0, 1] of the side
    assert abs(shares.mean() - 0.5) < 0.01
    assert abs(shares.std(0) - policies.CENTRE_SIGMA).max() < 0.005
    sides = np.concatenate([policies.sequence("CTR-IID", 16, "ade", str(i), 0)[:, 2] for i in range(500)])
    uiid = np.concatenate([policies.sequence("U-IID", 16, "ade", str(i), 0)[:, 2] for i in range(500)])
    assert abs(sides.mean() - uiid.mean()) < 0.01                 # the side drawn as U-IID's


def test_obj_still(boxes):
    looks = still_looks.fixed_looks("Obj", 21, "ade", "ade", "two", 0)
    assert looks.shape == (21, 3)
    x0, y0, x1, y1 = boxes["images"]["two"][0]                    # the first look on the most confident object's centre
    assert np.allclose(looks[0, :2], [y0 + y1 - 1, x0 + x1 - 1])
    assert np.array_equal(looks, still_looks.fixed_looks("Obj", 21, "ade", "ade", "two", 0))
    none = still_looks.fixed_looks("Obj", 21, "ade", "ade", "none", 0)
    rng = policies.rng_for(policies.seed_name("Obj"), 21, "ade", "none", 0)       # no box: U-IID looks of the same key
    assert np.allclose(none, [policies.uniform_look(rng) for _ in range(21)])


def test_obj_still_near_boxes(boxes):
    """About half of the looks after the first fall near a box: inside 3 sigma of one of the two boxes' centres."""
    near = []
    for view in range(200):
        looks = still_looks.fixed_looks("Obj", 21, "ade", "ade", "two", view)[1:]
        hit = np.zeros(len(looks), bool)
        for x0, y0, x1, y1 in boxes["images"]["two"]:
            r, c, h, w = y0 + y1 - 1, x0 + x1 - 1, 2 * (y1 - y0), 2 * (x1 - x0)
            hit |= (np.abs(looks[:, 0] - r) <= 3 * policies.BOX_SIGMA * h) & (np.abs(looks[:, 1] - c) <= 3 * policies.BOX_SIGMA * w)
        near.append(hit.mean())
    assert 0.5 <= np.mean(near) <= 0.75                            # the Gaussian half, plus U-IID looks that land there


def test_fixed_looks_other_policies(boxes):
    for policy in ("U-IID", "R-IID", "C2F", "CTR-IID"):
        assert np.array_equal(still_looks.fixed_looks(policy, 21, "ade", "ade", "one", 2), policies.sequence(policy, 21, "ade", "one", 2))
    with pytest.raises(SystemExit):
        still_looks.fixed_looks("Obj-MOV", 21, "ade", "ade", "one", 0)


def test_own_guide_probe(tmp_path):
    pytest.importorskip("canvit_pytorch")
    from canvit_pytorch.benchmarks import ade20k
    from canvit_pytorch.probes import SegmentationProbe

    from bench.job.adapter import Adapter
    from bench.job.run import own_guide

    torch.manual_seed(0)
    probe = SegmentationProbe(embed_dim=24, num_classes=ade20k.NUM_CLASSES, dropout=0.1, use_ln=True).eval()
    path = tmp_path / "canvas_probe.pt"
    torch.save(probe.state_dict(), path)
    record = {"model_id": "m"}
    record["look_guide"] = own_guide(record, path)
    assert record["look_guide"]["policy"] == "EG-C2F" and record["look_guide"]["file"] == str(path.resolve())
    with pytest.raises(SystemExit):
        own_guide(record, path)                                    # a record with its own look_guide keeps it
    adapter = Adapter.__new__(Adapter)
    adapter.record, adapter.device = record, "cpu"
    cells = torch.randn(2, 4, 4, 24)
    with torch.no_grad():
        assert torch.allclose(adapter.guide_logits(cells), probe(cells))
    json.dumps(record["look_guide"])
