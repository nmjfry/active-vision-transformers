"""Objects that enter the scored scene after the first frame: given at their first frame with a cell of the 32 x 32 grid, scored to the end
of the video by each set's official rule."""
from __future__ import annotations

from pathlib import Path
import sys
import types

import numpy as np
import pytest

from bench.job import tracking


def masks_with_a_late_object(frames: int = 6) -> list[np.ndarray]:
    found = []
    for t in range(frames):
        mask = np.zeros((32, 32), np.uint8)
        mask[2:10, 2:10] = 1                    # in the scene from the first frame
        if t >= 2:
            mask[20:30, 20:30] = 2              # enters at frame 2
        found.append(mask)
    return found


def test_spans_start_where_the_object_is_first_seen_and_end_by_each_sets_rule():
    masks = masks_with_a_late_object()
    assert tracking.object_spans(masks, "davis") == {1: (0, 4), 2: (2, 4)}       # DAVIS and MOSE leave out the last frame
    assert tracking.object_spans(masks, "ytvos") == {1: (0, 5), 2: (2, 5)}       # YouTube-VOS scores to the end
    late_only_last = masks_with_a_late_object()
    late_only_last[-1][0:2, 30:32] = 3
    assert 3 not in tracking.object_spans(late_only_last, "ytvos")                # seen only in the last frame: nothing to score


def test_a_late_object_is_propagated_from_its_given_mask(monkeypatch):
    metrics = types.ModuleType("davis2017.metrics")
    metrics.db_eval_iou = lambda truth, prediction, void=None: np.array([float((t & p).sum()) / max(float((t | p).sum()), 1.0) for t, p in zip(truth, prediction)])
    metrics.db_eval_boundary = metrics.db_eval_iou
    monkeypatch.setitem(sys.modules, "davis2017", types.ModuleType("davis2017"))
    monkeypatch.setitem(sys.modules, "davis2017.metrics", metrics)
    class Boundaries:      # tracking.BoundaryTruth reads the official boundary code: F through the stub above instead
        def __init__(self, truth, bound_th=0.008):
            self.truth = truth

        def f(self, object_id, first, prediction):
            return metrics.db_eval_boundary(self.truth[first:first + len(prediction)] == object_id, prediction).astype(float)

    monkeypatch.setattr(tracking, "BoundaryTruth", Boundaries)
    masks = masks_with_a_late_object()
    # features that tell the two objects and the background apart, the same in every frame: propagation can follow both
    features = np.zeros((len(masks), 32, 32, 8), np.float32)
    features[..., 0] = 1.0
    features[:, 2:10, 2:10, 1] = 5.0
    features[:, 20:30, 20:30, 2] = 5.0
    row = {"past_frames": 2, "neighbourhood": None, "top_k": 5, "temperature": 0.2}
    found = tracking.score(features, masks, row, dataset="davis")
    assert found["object_ids"] == [1, 2] and found["objects"][2]["start"] == 2
    assert (found["labels"][2][20:30, 20:30] == 2).all()               # the given frame shows the given mask
    assert found["objects"][2]["j"] > 0.9 and found["objects"][1]["j"] > 0.9
    assert found["j_frames"][2][:2] == [None, None] and len(found["j_frames"][2]) == len(masks) - 1 and found["j_frames"][2][-1] is None


def test_an_object_entering_by_a_sliver_starts_when_it_has_a_cell_of_the_grid():
    """A mask given while the object has no cell of the 32 x 32 grid would be empty for label propagation, so the
    object starts at the first frame it has one (pigs' third object: 36 px at frame 27, a cell from frame 28)."""
    import numpy as np

    from bench.job.tracking import grid_cells, object_spans

    masks = [np.zeros((480, 480), np.uint8) for _ in range(6)]
    masks[1][0:2, 0:2] = 3              # 4 px at the corner: no cell on the grid
    masks[2][0:30, 0:30] = 3            # two cells' width
    masks[3][0:30, 0:30] = 3
    masks[0][100:200, 100:200] = 1      # present from frame 0
    for mask in masks[1:]:
        mask[100:200, 100:200] = 1
    assert grid_cells(masks[1], 3) == 0 and grid_cells(masks[2], 3) > 0
    assert object_spans(masks, "davis") == {1: (0, 4), 3: (2, 4)}
    masks[2][:] = masks[3][:] = 0
    masks[2][100:200, 100:200] = masks[3][100:200, 100:200] = 1
    assert 3 not in object_spans(masks, "davis")         # never a cell: not tracked
