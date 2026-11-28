"""bench/information.py: the information a model's looks gather, the x-axis of the metric-information graph."""
from __future__ import annotations

import json

import numpy as np
import pytest

from bench import config, information as inf, policies, site

FOVEA = {"kind": "fovea", "fill": False, "zoom": 1.0, "scene": 512, "native": False}
WINDOW = {"kind": "window", "samples": 128, "scene": 512}
CENTRE = np.array([[[0.0, 0.0, 1.0]]], np.float32)


def raster(looks: np.ndarray, geo: dict) -> np.ndarray:
    """The definition pixel by pixel, for one sequence: each pixel's finest density so far, capped at 1."""
    W, H = inf.scene_size(geo)
    seen, out = np.zeros((H, W)), []
    for look in looks:
        if geo["kind"] == "fovea":
            squares, density = inf.fovea_squares(look[None, None], geo)
            pairs = zip(squares[0, 0], density)
        else:
            squares, density = inf.window_squares(look[None, None], geo)
            pairs = [(squares[0, 0], density[0, 0])]
        for (x0, y0, x1, y1), d in pairs:
            seen[int(round(y0)):int(round(y1)), int(round(x0)):int(round(x1))] = np.maximum(seen[int(round(y0)):int(round(y1)), int(round(x0)):int(round(x1))], d)
        out.append(np.minimum(seen, 1).sum() / (W * H))
    return np.array(out)


def test_one_look_gathers_its_tokens_samples_inside_the_scene():
    # the fovea's centre look on a 512 px scene: the 64, 128 and 384 px squares whole, the 768 px square's ring cut by the scene
    assert inf.info_after(CENTRE, FOVEA)[0, 0] == pytest.approx((64 ** 2 + (128 ** 2 - 64 ** 2) / 4 + (384 ** 2 - 128 ** 2) / 16 + (512 ** 2 - 384 ** 2) / 36) / 512 ** 2)
    assert inf.info_after(CENTRE, WINDOW)[0, 0] == pytest.approx(128 ** 2 / 512 ** 2)      # CanViT-B's whole-scene window: 128 x 128 samples
    # the filled centre: four 32 px tokens over the 64 px square; on the 1280 px scene the whole 172-token field lies inside
    assert inf.info_after(CENTRE, {**FOVEA, "fill": True, "scene": 1280})[0, 0] == pytest.approx((64 ** 2 / 4 + 3072 + 8192 + 12288 + 16384) / 1280 ** 2)


def test_tokens_finer_than_the_scenes_pixels_gain_nothing_more():
    # zoom 0.5: 8 and 16 px tokens of 16 x 16 samples, both capped at 1 sample a pixel
    expected = (0.75 * 64 ** 2 + (0.25 - 1 / 9) * 192 ** 2 + (1 / 9 - 1 / 16) * 384 ** 2 + (1 / 16) * 512 ** 2) / 512 ** 2
    assert inf.info_after(CENTRE, {**FOVEA, "zoom": 0.5})[0, 0] == pytest.approx(expected)
    small = np.array([[[0.0, 0.0, 0.1]]], np.float32)      # a 51 px window at 128 x 128 samples: the window's pixels, once each
    assert inf.info_after(small, WINDOW)[0, 0] == pytest.approx(51.2 ** 2 / 512 ** 2)


def test_looking_again_or_coarser_adds_nothing_and_c2f_tiles_reach_every_pixel():
    fine, whole = [0.5, 0.5, 0.25], [0.0, 0.0, 1.0]
    again = inf.info_after(np.array([[fine, fine, whole]], np.float32), WINDOW)[0]
    assert again[0] == again[1] and again[2] > again[1]      # the same window twice adds nothing; the coarse whole adds only outside it
    assert again[2] == pytest.approx((128 ** 2 + 128 ** 2 / 16 * 15) / 512 ** 2)
    assert inf.info_after(inf.c2f_tiles(21)[None], WINDOW)[0, [0, 4, 20]] == pytest.approx([1 / 16, 1 / 4, 1.0])


@pytest.mark.parametrize("policy", ["U-IID", "R-IID", "C2F"])
def test_the_union_areas_agree_with_the_definition_pixel_by_pixel(policy):
    for i, geo in enumerate((FOVEA, WINDOW, {**FOVEA, "scene": 720, "native": True}, {**FOVEA, "zoom": 2.0})):
        looks = np.stack([policies.sequence(policy, 21, "ade", f"ADE_val_{n:08d}", 0) for n in range(1, 4)])
        exact = inf.info_after(looks, geo)
        for b in range(len(looks)):
            assert exact[b] == pytest.approx(raster(looks[b], geo), abs=2e-3)       # rounding a window's edges to whole pixels


def test_the_geometry_comes_from_the_record():
    assert inf.geometry({"look_kind": "window", "tokens_per_look": 64, "scene_px": 512}) == {"kind": "window", "samples": 128, "scene": 512}
    assert inf.geometry({"look_kind": "fixation", "tokens_per_look": 160, "scene_px": 1280})["fill"] is True
    native = inf.geometry({"look_kind": "fixation", "tokens_per_look": 172, "scene_px": 720, "scene_aspect": "native"})
    assert inf.scene_size(native) == (1280, 720) and inf.signature(native) == "fovea-z1-s1280x720"
    assert inf.geometry({"look_kind": "fixation", "tokens_per_look": 100, "scene_px": 512}) is None      # a pattern the module does not know


def test_a_baseline_seeing_a_square_input_once_sits_at_its_share_of_the_scene():
    assert inf.one_pass_share({"one_pass": "DINOv3-B 256x256"}) == 0.25 and inf.one_pass_share({"one_pass": "DINOv3-B 512x512"}) == 1.0
    assert inf.one_pass_share({"one_pass": "DINOv3-B 960x1712"}) is None and inf.one_pass_share({"gflops": 26}) is None


def test_values_are_kept_per_geometry_task_policy_and_count(tmp_path, monkeypatch):
    monkeypatch.setenv("BENCH_ROOT", str(tmp_path))
    (tmp_path / "results").mkdir()
    kept = inf.Cache()
    still = kept.still("ade_square", "C2F", WINDOW)
    assert len(still) == 21 and still[20] == pytest.approx(1.0) and kept.still("ade", "C2F", WINDOW) is still      # both ADE tables share the looks
    assert kept.frame("davis", "EG-C2F", 5, WINDOW) == pytest.approx(0.25)
    assert kept.frame("davis_whole", "Obj", 4, FOVEA) is None and kept.frame("ssv2", "R-IID", 1, FOVEA) is None
    kept.save()
    stored = json.loads((tmp_path / "results" / "information.json").read_text())
    assert stored["definition"] == inf.DEFINITION and "window128-s512|ade|still|C2F|21" in stored["values"]
    (tmp_path / "results" / "information.json").write_text(json.dumps({"definition": "older", "values": stored["values"]}))
    assert inf.Cache().values == {}      # another definition: computed again


def test_box_policies_rebuild_the_tracking_jobs_looks():
    found = inf.tracker_boxes("davis")
    looks = inf.frame_looks("davis", False, "Obj", 4)
    assert len(looks) == sum(entry["frames"] for entry in found["videos"].values())
    video = next(iter(found["videos"]))
    entry = found["videos"][video]
    assert np.array_equal(looks[0], policies.box_looks("Obj", 4, {int(o): b[0] for o, b in entry["boxes"].items()}, entry["mover"], 0, "tracking", video, 0, 0))


def test_the_information_series_share_the_compute_graphs_names(tmp_path, monkeypatch):
    monkeypatch.setenv("BENCH_ROOT", str(tmp_path))
    rows = [{"model_id": "c", "label": "C", "policy": "EG-C2F", "state": "reset", "head": "lp", "budget": f"K={k}", "value": 50.0 + k, "roles": ["best"] if k == 4 else []}
            for k in (1, 2, 4)]
    still = [{"model_id": "f", "label": "F", "policy": "C2F", "head": "probe", "value": 46.0, "roles": ["best"], "curve": [[1, 40.0], [21, 46.0]]}]
    task = {"rows": [{"label": "DINOv3-B, 256 px", "kind": "measured", "value": 42.5, "flops": {"one_pass": "DINOv3-B 256x256"}, "teacher": "dinov3_vitb16"}]}
    kept = inf.Cache()
    video = site.information_series("davis", {"rows": []}, rows, {"c": WINDOW}, kept)
    assert [s["name"] for s in video] == ["C, EG-C2F reset"] and [p[:2] for p in video[0]["points"]] == [[6.25, 51.0], [pytest.approx(10.9375), 52.0], [pytest.approx(20.3125), 54.0]]
    images = site.information_series("ade_square", task, still, {"f": FOVEA}, kept)
    assert [s["name"] for s in images] == ["F, C2F probe", "DINOv3-B, 256 px"] and images[1]["points"][0][:2] == [25.0, 42.5]
    assert site.information_series("ade_square", {"rows": []}, still, {"f": None}, kept) == []      # no known geometry: no series


def test_one_centred_fixations_tiling_by_hand():
    # tile128 and tile64 alike at the centre of 512 px: every 128 px square lies within reach, so all is 64 px or finer; 64 px squares
    # within 64 px of the fixation split into 32 px, those within 32 px into 16 px: 16 px over 64 x 64, 32 px over the 128 x 128 ring
    centre = np.array([[[256, 256]]])
    expected = (64 ** 2 + (128 ** 2 - 64 ** 2) / 4 + (512 ** 2 - 128 ** 2) / 16) / 512 ** 2
    for case in ("tile64", "tile128"):
        assert inf.tiled_after(centre, FOVEA, case)[0] == pytest.approx(expected)
    # in a corner, tile128 leaves 128 px squares beyond 192 px and tile64 only beyond 384 px
    corner = np.array([[[0, 0]]])
    assert inf.tiled_after(corner, FOVEA, "tile128")[0] < inf.tiled_after(corner, FOVEA, "tile64")[0]


def test_tilings_agree_with_avit_token_sets_pixel_by_pixel():
    try:
        import sys

        sys.path.insert(0, str(config.CODE_ROOT.parent))
        from avit import tokensets
    except Exception as error:      # noqa: BLE001 - the package needs torch and its own imports
        pytest.skip(f"avit does not import here: {error}")
    rng = np.random.default_rng(0)
    for case in ("tile64", "tile128"):
        for zoom in (1.0, 2.0):
            for _ in range(20):
                fix = rng.integers(0, 512, (int(rng.integers(1, 5)), 2))
                layout = tokensets.make_layout(case, fix, 1.0 / zoom, np.random.default_rng(1), 512)
                side, frame = layout.Sr, np.zeros((layout.Sr, layout.Sr))
                assert len(layout) <= tokensets.CAP
                for x0, y0, s in layout.boxes:
                    frame[max(y0, 0):y0 + s, max(x0, 0):x0 + s] = min(1.0, (16 * side / (s * 512)) ** 2)
                assert inf.tiled_after(fix[None], {**FOVEA, "zoom": zoom}, case)[0] == pytest.approx(frame.mean())


def test_tiled_multi_policies_are_counted_by_their_tilings(tmp_path, monkeypatch):
    monkeypatch.setenv("BENCH_ROOT", str(tmp_path))
    (tmp_path / "results").mkdir()
    kept = inf.Cache()
    looks = inf.frame_looks("davis", False, "Obj-Tile128", 8)
    by_hand = inf.tiled_after(policies.to_pixels(np.stack(looks), 512), FOVEA, "tile128").mean()
    assert kept.frame("davis", "Obj-Tile128", 8, FOVEA) == pytest.approx(by_hand, abs=1e-6)
    assert kept.frame("davis", "Obj-Tile", 8, FOVEA) != kept.frame("davis", "Obj-Overlap", 8, FOVEA)      # the same fixations, another layout
    assert kept.frame("davis", "Obj-Tile", 4, {**FOVEA, "scene": 720, "native": True}) is None      # a tiling needs a square scene
    assert kept.frame("davis", "Obj-Tile", 4, WINDOW) is None
    assert inf.separate("Obj-Overlap") and not inf.separate("Obj-Tile")
