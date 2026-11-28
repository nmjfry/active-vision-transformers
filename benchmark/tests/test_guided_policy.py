"""EG-C2F (bench.policies.EntropyGuidedC2F): C2F's levels in order, within a level the unvisited tile of highest mean entropy."""
import numpy as np
import pytest
import torch

from bench import policies


def reference_order(entropies: list[np.ndarray], count: int, grid: int) -> list[tuple]:
    """The rule written out with numpy: per level, the tile with the highest mean entropy over its cells among those not yet visited."""
    looks, level = [], 0
    while len(looks) < count:
        tiles = policies.quadtree_level(level)
        n = 2**level
        visited: set[int] = set()
        for _ in tiles:
            if len(looks) == count:
                break
            if level == 0:
                looks.append(tiles[0])
                continue
            entropy = entropies[len(looks)]
            side = grid // n
            means = [entropy[r * side:(r + 1) * side, c * side:(c + 1) * side].mean() for r in range(n) for c in range(n)]
            chosen = max((i for i in range(len(tiles)) if i not in visited), key=lambda i: (means[i], -i))
            visited.add(chosen)
            looks.append(tiles[chosen])
        level += 1
    return looks


@pytest.mark.parametrize("count", [1, 2, 4, 5, 8, 16, 21])
def test_entropy_guided_follows_the_rule(count):
    grid, rng = 32, np.random.default_rng(count)
    entropies = [rng.random((grid, grid)).astype(np.float32) for _ in range(count)]
    guide = policies.EntropyGuidedC2F(count, grid)
    looks = [guide.look(g, torch.from_numpy(entropies[g]) if guide.needs_entropy(g) else None) for g in range(count)]
    assert looks == reference_order(entropies, count, grid)
    assert looks[0] == (0.0, 0.0, 1.0)      # the whole scene first, as C2F
    assert not guide.needs_entropy(0)


def test_entropy_guided_covers_each_level_once():
    guide = policies.EntropyGuidedC2F(21, 32)
    flat = torch.zeros(32, 32)
    looks = [guide.look(g, flat if guide.needs_entropy(g) else None) for g in range(21)]
    assert sorted(looks[1:5]) == sorted(policies.quadtree_level(1))
    assert sorted(looks[5:21]) == sorted(policies.quadtree_level(2))
    assert looks[1:5] == policies.quadtree_level(1)      # equal entropy: row-major order, as torch.argmax breaks ties


def test_tiles_are_coarse_to_fine_tiles():
    for level in range(4):
        tiles = policies.quadtree_level(level)
        c2f = policies.coarse_to_fine(np.random.default_rng(0), sum(4**i for i in range(level + 1)))[-len(tiles):]
        assert sorted(tiles) == sorted(c2f)


def test_guided_policy_has_no_fixed_sequence():
    with pytest.raises(ValueError):
        policies.sequence("EG-C2F", 4, "tracking", "video", 0, 0)


def test_box_looks_first_look_and_spread():
    """Obj: the first look at the turn's object's box centre; later looks half from the box Gaussian, half U-IID; Obj-MOV: the mover."""
    boxes = {1: [0.1, 0.1, 0.3, 0.5], 2: [0.6, 0.6, 0.9, 0.8], 3: None}
    centre = {1: (0.1 + 0.5 - 1, 0.1 + 0.3 - 1), 2: (0.6 + 0.8 - 1, 0.6 + 0.9 - 1)}
    for frame in range(4):
        looks = policies.box_looks("Obj", 1, boxes, 2, frame, "tracking", "v", 0, frame)
        assert np.allclose(looks[0, :2], centre[[1, 2][frame % 2]])
        looks = policies.box_looks("Obj-MOV", 1, boxes, 2, frame, "tracking", "v", 0, frame)
        assert np.allclose(looks[0, :2], centre[2])
    many = np.concatenate([policies.box_looks("Obj-MOV", 16, boxes, 2, t, "tracking", "v", 0, t)[1:] for t in range(400)])
    near = (np.abs(many[:, 0] - centre[2][0]) < 4 * 0.25 * 2 * 0.2) & (np.abs(many[:, 1] - centre[2][1]) < 4 * 0.25 * 2 * 0.3)
    # half from the Gaussian (all within 4 sigma), plus the U-IID half landing in that region (0.8 x 1.2 of the 2 x 2 scene) by chance
    assert abs(near.mean() - (0.5 + 0.5 * 0.8 * 1.2 / 4)) < 0.03
    assert np.abs(many[:, :2]).max() <= 1


def test_box_looks_without_boxes_are_uniform_and_fixed():
    a = policies.box_looks("Obj", 4, {1: None}, None, 0, "tracking", "v", 0, 0)
    b = policies.box_looks("Obj", 4, {1: None}, None, 0, "tracking", "v", 0, 0)
    assert np.array_equal(a, b) and a.shape == (4, 3)
    with pytest.raises(ValueError):
        policies.sequence("Obj", 4, "tracking", "v", 0, 0)


def test_an_oracle_policy_is_never_a_headline():
    from bench import site

    row = {"policy": "Obj-MOV", "check_failures": {}}
    assert not site.headline_ready(row)
    assert site.headline_ready({**row, "policy": "Obj"})


def test_box_layout_puts_the_objects_first_then_uniform():
    boxes = {1: [0.1, 0.1, 0.3, 0.5], 2: [0.6, 0.6, 0.9, 0.8], 3: None}
    looks = policies.box_layout(4, boxes, 0, "tracking", "v", 0, 0)
    assert np.allclose(looks[0, :2], (0.1 + 0.5 - 1, 0.1 + 0.3 - 1)) and np.allclose(looks[1, :2], (0.6 + 0.8 - 1, 0.6 + 0.9 - 1))
    assert looks.shape == (4, 3) and np.abs(looks[:, :2]).max() <= 1
    one = [policies.box_layout(1, boxes, t, "tracking", "v", 0, t)[0, :2] for t in range(2)]
    assert np.allclose(one[0], looks[0, :2]) and np.allclose(one[1], looks[1, :2])      # more objects than K: in turn
    assert [(g.start, g.stop) for g in policies.fixation_groups(16)] == [(0, 4), (4, 8), (8, 12), (12, 16)]
    assert [(g.start, g.stop) for g in policies.fixation_groups(2)] == [(0, 2)]


def test_box_layout_sampled_rest_goes_to_the_least_covered_objects():
    boxes = {1: [0.1, 0.1, 0.3, 0.5], 2: [0.6, 0.6, 0.9, 0.8], 3: None}
    centres = np.array([(0.1 + 0.5 - 1, 0.1 + 0.3 - 1), (0.6 + 0.8 - 1, 0.6 + 0.9 - 1)])
    sigma = 0.25 * 2 * np.array([[0.4, 0.2], [0.2, 0.3]])          # BOX_SIGMA x (height, width) per object, in [-1, 1] units
    for policy in ("Obj-MFS-Overlap", "Obj-Overlap"):
        looks = policies.box_layout(16, boxes, 0, "tracking", "v", 0, 0, policy=policy)
        assert looks.shape == (16, 3) and np.abs(looks[:, :2]).max() <= 1
        assert np.allclose(looks[0, :2], centres[0]) and np.allclose(looks[1, :2], centres[1])      # the centres first
    many = np.concatenate([policies.box_layout(16, boxes, t, "tracking", "v", 0, t, policy="Obj-Overlap")[2:, :2] for t in range(200)])
    near = np.stack([(np.abs(many - c) < 4 * s).all(-1) for c, s in zip(centres, sigma)], 1)
    assert near.any(1).mean() > 0.99                                  # Obj-Overlap: every further fixation around an object
    assert abs(near[:, 0].mean() - near[:, 1].mean()) < 0.02          # the fewest-covered rule shares them out evenly
    mixed = np.concatenate([policies.box_layout(16, boxes, t, "tracking", "v", 0, t, policy="Obj-MFS-Overlap")[2:, :2] for t in range(200)])
    share = np.stack([(np.abs(mixed - c) < 4 * s).all(-1) for c, s in zip(centres, sigma)], 1).any(1).mean()
    uniform = np.random.default_rng(1).uniform(-1, 1, (200000, 2))       # where a U-IID place lands by chance
    land = np.stack([(np.abs(uniform - c) < 4 * s).all(-1) for c, s in zip(centres, sigma)], 1).any(1).mean()
    assert abs(share - (0.5 + 0.5 * land)) < 0.03                     # half around objects, plus the U-IID half landing there
    one = [policies.box_layout(1, boxes, t, "tracking", "v", 0, t, policy=p)[0, :2] for p in ("Obj-MF-Overlap", "Obj-MFS-Overlap", "Obj-Overlap") for t in (0,)]
    assert np.allclose(one[0], one[1]) and np.allclose(one[0], one[2])      # K = 1: the same box centre for all three


def test_box_draws_are_keyed_by_their_seed_names():
    """Box policies draw from rng_for under their SEED names (BOX-...), so a policy's looks do not depend on what it is called: on a frame
    without a box every look is U-IID's, from the generator of the seed name."""
    def uniform(seed, count):
        rng = policies.rng_for(seed, count, "tracking", "v", 0, 0)
        return np.asarray([policies.uniform_look(rng) for _ in range(count)], dtype=np.float32)

    for policy, seed in (("Obj", "BOX-CYC"), ("Obj-MOV", "BOX-MOV")):
        assert np.array_equal(policies.box_looks(policy, 5, {1: None}, None, 0, "tracking", "v", 0, 0), uniform(seed, 5))
    for policy, seed in (("Obj-MF-Overlap", "BOX-MF"), ("Obj-Overlap", "BOX-MFO"), ("Obj-Tile", "BOX-MFO"), ("Obj-MFS-Tile128", "BOX-MFS")):
        assert np.array_equal(policies.box_layout(5, {1: None}, 0, "tracking", "v", 0, 0, policy=policy), uniform(seed, 5))
    assert {policies.seed_name(p) for p in policies.REGION} == {"GT-MASK-IID", "GT-BOX-IID", "BOX-IID", "BOX1-IID"}


def test_tile_cases_keep_the_layouts_fixations():
    assert policies.multi_layout("Obj-Tile128") == "MFO" and policies.multi_case("Obj-Tile128") == "tile128"
    assert policies.multi_layout("Obj-MF-Overlap") == "MF" and policies.multi_case("Obj-MF-Overlap") == "separate"
    assert policies.multi_case("Obj-MFS-Tile") == "tile64" and len(policies.MULTI) == 9
    assert policies.multi_name("MFO") == "Obj-Overlap" and policies.multi_name("MFO", "Tile") == "Obj-Tile"
    assert policies.multi_name("MF", "Tile128") == "Obj-MF-Tile128" and policies.multi_layout("Obj-Tile128") == "MFO"
    assert set(policies.MULTI) <= set(policies.SEED)
    assert policies.multi_layout("Obj-Overlap") == policies.multi_layout("Obj-Tile") == "MFO" and policies.multi_case("Obj-Tile") == "tile64"
    boxes = {1: [0.1, 0.1, 0.3, 0.5], 2: [0.6, 0.6, 0.9, 0.8]}
    for base in policies.MULTI_LAYOUTS:
        for word in ("Tile", "Tile128"):
            for k in (1, 4, 16):
                assert np.array_equal(policies.box_layout(k, boxes, 3, "tracking", "v", 0, 3, policy=policies.multi_name(base)),
                                      policies.box_layout(k, boxes, 3, "tracking", "v", 0, 3, policy=policies.multi_name(base, word)))


def test_a_setting_name_finds_its_own_policy():
    from bench import view

    names = sorted(policies.GUIDED + policies.BOXED + policies.MULTI + policies.POLICIES, key=len, reverse=True)
    pick = lambda setting: next(p for p in names if setting == p.replace("-", "_") or setting.startswith(p.replace("-", "_") + "_"))  # noqa: E731
    assert pick("Obj_MF_Tile_K4_v0_reset") == "Obj-MF-Tile" and pick("Obj_MF_Overlap_K4_v0_reset") == "Obj-MF-Overlap" and pick("Obj_Tile128_K2_v0_keep") == "Obj-Tile128"
    assert "key=len, reverse=True" in open(view.__file__).read()


def test_a_multi_frame_is_charged_each_look_at_its_own_count():
    from bench import record

    entry = {"per_look": 26.0, "read": 8.0, "by_count": {"1": 26.0, "2": 17.0, "4": 12.0}}
    assert record.cost_of(entry, 1, "Obj-MF-Tile") == 26.0 + 8.0
    assert record.cost_of(entry, 2, "Obj-MF-Tile") == 2 * 17.0 + 8.0
    assert record.cost_of(entry, 8, "Obj-MF-Tile") == 8 * 12.0 + 8.0           # two looks of four
    assert record.cost_of(entry, 8, "U-IID") == 8 * 26.0 + 8.0                 # not a MULTI policy: K x per_look
    assert record.cost_of({"per_look": 18.0, "read": 1.6}, 4, "Obj-MF-Overlap") == 4 * 18.0 + 1.6     # no per-count measurement


def test_the_overview_budget_charges_a_multi_row_as_the_graphs_do(monkeypatch):
    from bench import site

    entry = {"per_look": 26.0, "read": 8.0, "by_count": {"1": 26.0, "2": 17.0, "4": 12.0}}
    monkeypatch.setattr(site, "look_entry", lambda *args, **kwargs: entry)
    row = {"model_id": "m", "policy": "Obj-Tile", "budget": "K=16", "value": 60.0}
    assert site.budget_points("davis", row, {}) == [[16 * 12.0 + 8.0, 60.0, "K=16"]]      # four looks of four, not 16 x per_look
    curve = {"model_id": "m", "policy": "Obj-Tile", "budget": "16", "value": 40.0, "curve": [[1, 30.0], [2, 35.0], [16, 40.0]]}
    assert site.budget_points("ade_square", curve, {}) == [[34.0, 30.0, "1 fixations"], [42.0, 35.0, "2 fixations"], [200.0, 40.0, "16 fixations"]]
