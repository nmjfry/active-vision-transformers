"""tokens.device_tokens (the token sets' tokens and geometry on the device, from the scene's integral image and one packed layout)
against avit's own tokensets.tokens, on the CPU: every case the multi-fixation policies run at zoom 1, fixations at the
scene's corners and edges (boxes partly outside the scene) and inside, one and several scenes (padded to the batch's largest look)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from bench.job import tokens

PACKAGE = Path(__file__).resolve().parents[2] / "avit" / "tokensets.py"


@pytest.fixture(scope="module")
def sets():
    if not PACKAGE.exists():
        pytest.skip("the avit package is not beside the benchmark")
    sys.path.insert(0, str(PACKAGE.parents[1]))
    try:
        return importlib.import_module("avit.tokensets")
    finally:
        sys.path.pop(0)


class Holder:      # what HostTokenSets reads of the package's TokenSetGlimpser
    encoder = model = None


def compare(sets, scenes, layouts):
    S = scenes.shape[-1]
    holder = tokens.HostTokenSets(Holder(), sets)
    packed, M = holder.pack(layouts, S)
    sides = torch.as_tensor(np.asarray(sets.SIDES, dtype=np.float64))
    got = tokens.device_tokens(tokens.scene_integral(scenes), S, torch.from_numpy(packed), M, sides)
    ref = sets.tokens(scenes, layouts)
    assert torch.equal(got[0], ref[0])
    assert set(got[1]) == set(ref[1]) and all(torch.equal(got[1][k], ref[1][k]) for k in ref[1])
    assert torch.equal(got[2], ref[2]) and torch.equal(got[3], ref[3])


@pytest.mark.parametrize("case", ["separate", "tile64", "tile128"])
def test_device_tokens_equal_the_packages(sets, case):
    S = 512
    g = torch.Generator().manual_seed(0)
    scenes = torch.randint(0, 256, (2, 3, S, S), dtype=torch.uint8, generator=g)
    rng = np.random.default_rng(0)
    places = [[[0, 0]], [[511, 511]], [[0, 300], [511, 20]], [[256, 256], [10, 500], [500, 10], [300, 0]]]
    places += [rng.integers(0, S, (f, 2)).tolist() for f in (1, 2, 4) for _ in range(3)]
    looks = [sets.make_layout(case, p, 1.0, rng, S) for p in places]
    for look in looks:          # one scene a look
        compare(sets, scenes[:1], [look])
    for a, b in zip(looks[::2], looks[1::2]):      # two scenes, the shorter look padded
        compare(sets, scenes, [a, b])
