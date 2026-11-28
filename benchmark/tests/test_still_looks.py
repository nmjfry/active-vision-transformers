"""bench/job/still_looks.py: Obj-Overlap and EG-C2F on the still-image tasks, and how the site names their rows."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from bench import information, policies, site
from bench.job import still_looks

BOXES = {"task": "ade", "detector": "yolo11n.pt", "mean_objects": 1.0, "images_without_boxes": 1,
         "images": {"with": [[0.1, 0.2, 0.3, 0.6]], "two": [[0.5, 0.5, 0.7, 0.9], [0.0, 0.0, 0.2, 0.2]], "none": []}}


@pytest.fixture
def boxes(monkeypatch):
    monkeypatch.setitem(still_looks._CACHE, "ade", BOXES)
    return BOXES


class Fake:
    """An adapter that records its looks: a 4 x 4 canvas whose entropy is highest in the cell (row, col) = (3, 0)."""
    grid, window, scene_px = 4, False, 512

    def __init__(self):
        self.keep_canvas, self.looks, self.multi = False, [], []

    def start(self, batch):
        return None

    def places(self, looks, size=None):
        return policies.to_pixels(looks, size or self.scene_px)

    def look(self, state, scenes, places):
        assert self.keep_canvas
        self.looks.append(np.asarray(places).copy())
        return (state or 0) + 1

    def look_multi(self, state, scenes, places, case):
        assert case == policies.MULTI_CASE
        self.multi.append(np.asarray(places).copy())
        return (state or 0) + 1

    def canvas(self, state):
        return torch.zeros(2, 4, 4, 8)

    def guide_logits(self, cells):
        logits = torch.zeros(len(cells), 3, 4, 4)
        logits[:, 0] = 5.0
        logits[:, :, 3, 0] = 0.0      # an even distribution there: the most entropy
        return logits


def test_obj_overlap_fixes_each_box_centre_first_and_falls_back_to_u_iid(boxes):
    looks = still_looks.multi_looks("Obj-Overlap", 4, "ade", ["with", "two", "none"], 0)
    assert looks.shape == (3, 4, 3)
    assert looks[0, 0, :2] == pytest.approx([0.2 + 0.6 - 1, 0.1 + 0.3 - 1])      # row and column of the box centre in [-1, 1]
    assert [tuple(np.round(looks[1, i, :2], 4)) for i in range(2)] == [(0.4, 0.2), (-0.8, -0.8)]      # both boxes, in the detector's order
    assert np.array_equal(looks, still_looks.multi_looks("Obj-Overlap", 4, "ade", ["with", "two", "none"], 0))      # keyed, so repeatable
    assert not np.array_equal(looks[2], still_looks.multi_looks("Obj-Overlap", 4, "ade", ["none"], 1)[0])      # another view, other draws
    assert still_looks.described("ade")["detector"] == "yolo11n.pt"


def test_a_multi_row_runs_its_fixations_four_a_look_and_reads_once(boxes):
    fake = Fake()
    places = fake.places(still_looks.multi_looks("Obj-Overlap", 16, "ade", ["with", "two"], 0))
    state, _ = still_looks.multi_rollout(fake, torch.zeros(2, 3, 512, 512), places)
    assert state == 4 and [m.shape for m in fake.multi] == [(2, 4, 2)] * 4 and np.array_equal(np.concatenate(fake.multi, 1), places)


def test_eg_c2f_chooses_from_each_scenes_canvas_and_mirrors_for_the_mirror_images():
    fake, seen = Fake(), []
    spent = still_looks.guided_rollout(fake, torch.zeros(2, 3, 512, 512), 5, lambda g, state: seen.append(g), mirror=True)
    assert seen == [0, 1, 2, 3, 4] and spent >= 0 and fake.keep_canvas is False      # the canvas setting is given back
    assert fake.looks[0][0].tolist() == [256, 256] and fake.looks[0][1].tolist() == [255, 256]      # the whole scene; its mirror
    assert fake.looks[1][0].tolist() == [128, 384]      # the quadrant over the canvas's most uncertain cell (row 3, column 0)
    assert fake.looks[1][1].tolist() == [511 - 128, 384]
    assert len({tuple(look[0]) for look in fake.looks[1:]}) == 4      # the four quadrants, each once


def test_the_site_names_a_multi_rows_points_by_fixations_and_its_boxes():
    assert site.reading("Obj-Overlap", 8) == "8 fixations" and site.reading("C2F", 8) == "glimpse 8"
    row = {"policy": "Obj-Overlap", "multi_fixation": {"case": "separate", "per_look": 4}, "still_boxes": {"detector": "yolo11n.pt", "mean_objects": 3.06}}
    tuned = site.conditions(row, {"has_weights": True, "train_args": {"tile": True}, "train_policy_names": ["U-IID"]}, "ade_square")
    plain = site.conditions(row, {"has_weights": True, "train_args": {"tile": False}}, "ade_square")
    assert "an image's fixations" in tuned and "fine-tuned with looks of several fixations" in tuned and "YOLO11n boxes of the image" in tuned
    assert "no training for it" in plain


def test_the_information_of_a_multi_row_counts_its_fixations_union(boxes, tmp_path, monkeypatch):
    monkeypatch.setenv("BENCH_ROOT", str(tmp_path))
    kept = information.Cache()
    geo = {"kind": "fovea", "fill": False, "zoom": 1.0, "scene": 512, "native": False}
    one, four = kept.still_multi("ade_square", "Obj-Overlap", 1, geo), kept.still_multi("ade_square", "Obj-Overlap", 4, geo)
    assert 0 < one < four <= 1 and kept.still_multi("ade_square", "Obj-Overlap", 4, {"kind": "window", "samples": 128, "scene": 512}) is None
    assert kept.still_multi("ade_square", "U-IID", 4, geo) is None
