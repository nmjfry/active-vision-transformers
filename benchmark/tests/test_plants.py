"""Each test plants one error of the kind that passes every shape check, and requires the checker to name it.

The folder is synthetic by default. With BENCH_TEST_MODEL set to a real exported model folder, the same plants run on its outputs.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import pytest

from bench import policies, site, validate
from bench.job import checks as C

S, G, D = 1280, 32, 768
COUNTS = [1, 2, 4, 8]
N_SCENES = 12
RECORD = {"scene_px": S, "output_grid": G, "memory": "canvas"}
REAL = os.environ.get("BENCH_TEST_MODEL")


def cell_centres() -> tuple[np.ndarray, np.ndarray]:
    return np.mgrid[0:G, 0:G][::-1] * (S / G) + S / G / 2


def synthetic_teacher(rng: np.random.Generator) -> np.ndarray:
    """A shared mean plus scene content, so another scene's raw cosine sits near the real model's 0.55."""
    shared = rng.normal(0, 1, D)
    return shared + 0.9 * rng.normal(0, 1, (N_SCENES, G, G, D))


def synthetic_outputs(teacher: np.ndarray, places: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A canvas-like model: each look reveals the teacher near its place. Output (scenes, counts, G, G, D)."""
    xx, yy = cell_centres()
    out = np.zeros((N_SCENES, len(COUNTS), G, G, D), np.float32)
    for i in range(N_SCENES):
        seen = np.zeros((G, G, 1))
        for c, n in enumerate(COUNTS):
            for x, y in places[i, :n]:
                seen = np.maximum(seen, (np.hypot(xx - x, yy - y) <= 160)[..., None] * 1.0)
            blurred = teacher[i].mean((0, 1), keepdims=True)
            out[i, c] = 0.6 * blurred + 0.4 * teacher[i] * 0.3 + seen * 0.7 * teacher[i]
    return out + 0.01 * rng.normal(0, 1, out.shape).astype(np.float32)


def write_index(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=validate.INDEX_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def make_folder(root: Path) -> tuple[Path, dict | None]:
    """A complete, correct export. Returns the folder and the standardisation statistics."""
    rng = np.random.default_rng(0)
    folder = root / "model"
    outputs = folder / "outputs"
    (folder / "scenes").mkdir(parents=True)
    outputs.mkdir()
    teacher = synthetic_teacher(rng)
    places = rng.integers(0, S, (N_SCENES, COUNTS[-1], 2))
    files = []
    for i in range(N_SCENES):
        files.append(f"{i}.png")
        Image.new("RGB", (S, S)).save(folder / "scenes" / files[-1])
    rows, fixations = [], places.tolist()
    rowcol = [[[y / (S / 2) - 1, x / (S / 2) - 1] for x, y in scene] for scene in fixations]
    for strategy in ("grid", "random"):
        np.save(outputs / f"{strategy}_features.npy", synthetic_outputs(teacher, places, rng).astype(np.float16))
        for i in range(N_SCENES):
            for c, n in enumerate(COUNTS):
                rows.append({"scene_id": str(i), "scene_file": files[i], "strategy": strategy, "n_glimpses": n, "fixations_px_xy": json.dumps(fixations[i][:n]),
                             "features_file": f"{strategy}_features.npy", "scene_index": i, "count_index": c})
    np.save(outputs / "dinov3_targets.npy", teacher.astype(np.float16))
    write_index(outputs / "index.csv", rows)
    strategy_meta = {"fixations_px_xy": fixations, "fixations_canvit_rowcol": rowcol}
    (outputs / "meta.json").write_text(json.dumps({"strategies": {"grid": strategy_meta, "random": strategy_meta}, "counts": COUNTS, "n_scenes": N_SCENES,
                                                   "scene_files": files, "scene_ids": [str(i) for i in range(N_SCENES)]}))
    return folder, {"mean": teacher.mean((0, 1, 2)).astype(np.float32), "std": teacher.std((0, 1, 2)).astype(np.float32)}


@pytest.fixture(params=["synthetic"] + (["real"] if REAL else []))
def export(request, tmp_path):
    if request.param == "synthetic":
        return make_folder(tmp_path)
    folder = tmp_path / "model"
    (folder / "outputs").mkdir(parents=True)
    source = Path(REAL)
    for path in (source / "outputs").iterdir():
        if not path.name.endswith("_canvas.npy"):
            (folder / "outputs" / path.name).symlink_to(path)
    (folder / "scenes").symlink_to(source / "scenes")
    from bench.ingest import load_stats

    return folder, load_stats(source)


def result(folder: Path, stats):
    checks, _ = validate.validate_export(folder, RECORD, stats)
    return {c.name: c for c in checks}


def failed_names(folder: Path, stats) -> set[str]:
    return {c.name for c in validate.failed(validate.validate_export(folder, RECORD, stats)[0])}


def replace(path: Path, writer) -> None:
    """Write through a symlink-free copy, so a real model's files are never touched."""
    if path.is_symlink():
        target = path.resolve()
        path.unlink()
        shutil.copy2(target, path)
    writer(path)


def strategies_of(folder: Path) -> list[str]:
    return sorted(json.loads((folder / "outputs" / "meta.json").read_text())["strategies"])


def test_correct_export_passes(export):
    folder, stats = export
    assert failed_names(folder, stats) == set()


def test_swapped_row_and_column_everywhere(export):
    """Both coordinate forms agree with each other, so only the output's own change can reveal this."""
    folder, stats = export
    meta_path, index_path = folder / "outputs" / "meta.json", folder / "outputs" / "index.csv"
    meta = json.loads(meta_path.read_text())
    for entry in meta["strategies"].values():
        entry["fixations_px_xy"] = [[place[::-1] for place in scene] for scene in entry["fixations_px_xy"]]
        entry["fixations_canvit_rowcol"] = [[place[::-1] for place in scene] for scene in entry["fixations_canvit_rowcol"]]
    replace(meta_path, lambda p: p.write_text(json.dumps(meta)))
    rows = validate.read_index(index_path)
    for row in rows:
        row["fixations_px_xy"] = json.dumps([place[::-1] for place in row.pop("fixations")])
    replace(index_path, lambda p: write_index(p, rows))
    assert "output changes at the look's place" in failed_names(folder, stats)


def test_coordinate_forms_disagree(export):
    folder, stats = export
    path = folder / "outputs" / "meta.json"
    meta = json.loads(path.read_text())
    for entry in meta["strategies"].values():
        entry["fixations_canvit_rowcol"] = [[place[::-1] for place in scene] for scene in entry["fixations_canvit_rowcol"]]
    replace(path, lambda p: p.write_text(json.dumps(meta)))
    assert "row and column order" in failed_names(folder, stats)


def test_features_slipped_by_one_scene(export):
    folder, stats = export
    name = strategies_of(folder)[0]
    path = folder / "outputs" / f"{name}_features.npy"
    shifted = np.roll(np.load(path), 1, axis=0)
    replace(path, lambda p: np.save(p, shifted))
    assert f"{name} scene order" in failed_names(folder, stats)


def test_standardised_values(export):
    folder, stats = export
    name = strategies_of(folder)[0]
    path = folder / "outputs" / f"{name}_features.npy"
    raw = np.load(path).astype(np.float32)
    cells = raw.reshape(*raw.shape[:2], G * G, D)      # a real model's statistics are per cell (cells, D)
    standardised = ((cells - stats["mean"]) / stats["std"]).reshape(raw.shape).astype(np.float16)
    replace(path, lambda p: np.save(p, standardised))
    assert f"{name} raw space" in failed_names(folder, stats)


def test_missing_index_row(export):
    folder, stats = export
    path = folder / "outputs" / "index.csv"
    rows = validate.read_index(path)
    for row in rows:
        row.pop("fixations")
    replace(path, lambda p: write_index(p, rows[:-1]))
    names = failed_names(folder, stats)
    assert "index rows" in names and "every scene and count listed" in names


def test_not_a_number(export):
    folder, stats = export
    name = strategies_of(folder)[0]
    path = folder / "outputs" / f"{name}_features.npy"
    array = np.array(np.load(path))
    array[0, 0, 0, 0, 0] = np.nan
    replace(path, lambda p: np.save(p, array))
    assert f"{name} features finite" in failed_names(folder, stats)


def test_float32_instead_of_float16(export):
    folder, stats = export
    name = strategies_of(folder)[0]
    path = folder / "outputs" / f"{name}_features.npy"
    array = np.load(path).astype(np.float32)
    replace(path, lambda p: np.save(p, array))
    assert f"{name} features shape" in failed_names(folder, stats)


# Look sequences: every model and machine must see the same ones.

@pytest.mark.parametrize("policy", policies.POLICIES)
def test_sequence_is_a_function_of_its_key(policy):
    a, b = policies.sequence(policy, 21, "ade", "x", 0), policies.sequence(policy, 21, "ade", "x", 0)
    assert a.shape == (21, 3) and (a == b).all()
    assert np.abs(a[:, :2]).max() <= 1 and (a[:, 2] > 0).all() and (a[:, 2] <= 1).all()


def test_sequence_changes_with_the_key():
    assert not (policies.sequence("R-IID", 8, "a", 0) == policies.sequence("R-IID", 8, "a", 1)).all()
    assert not (policies.sequence("R-IID", 8, "a", 0) == policies.sequence("R-IID", 8, "b", 0)).all()


def test_coarse_to_fine_order():
    looks = policies.sequence("C2F", 5, "x")
    assert (looks[0] == policies.FULL).all()
    assert sorted(map(tuple, looks[1:, :2].tolist())) == [(-0.5, -0.5), (-0.5, 0.5), (0.5, -0.5), (0.5, 0.5)]
    assert (policies.sequence("F-IID", 3, "x")[0] == policies.FULL).all()
    assert (policies.sequence("RFS", 3, "x") == policies.FULL).all()


def test_fine_to_coarse_reverses_coarse_to_fine_and_ends_on_the_full_scene():
    looks = policies.sequence("F2C", 5, "x")
    assert (looks[-1] == policies.FULL).all() and (looks[:-1, 2] == 0.5).all()


def test_to_pixels_axes():
    """Row goes to y and col goes to x, and the far corner stays inside the scene."""
    assert policies.to_pixels(np.array([[0.5, -0.5, 1.0]]), 1280).tolist() == [[320, 960]]
    assert policies.to_pixels(np.array([[1.0, 1.0, 1.0]]), 1280).tolist() == [[1279, 1279]]


# Checks on video outputs while they are in memory.

def video(frames: int = 24, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A teacher that drifts through time and a keep output that changes only near each frame's look."""
    rng = np.random.default_rng(seed)
    shared = np.random.default_rng(99).normal(0, 1, 64)
    content = np.cumsum(0.25 * rng.normal(0, 1, (frames, G, G, 64)), 0)
    teacher = shared + content
    places = rng.integers(160, S - 160, (frames, 2))
    xx, yy = cell_centres()
    keep = np.zeros_like(teacher)
    keep[0] = teacher[0]
    for t in range(1, frames):
        near = (np.hypot(xx - places[t, 0], yy - places[t, 1]) <= 160)[..., None]
        keep[t] = np.where(near, teacher[t], keep[t - 1])
    return teacher, keep, places


def test_reset_output_of_its_own_frame_passes_and_a_slipped_one_fails():
    teacher, _, _ = video()
    reset = teacher + 0.05
    assert C.reset_alignment(reset, teacher)["ok"]
    assert not C.reset_alignment(np.roll(reset, 1, axis=0), teacher)["ok"]


def test_a_video_that_barely_moves_ties_and_passes():
    """Neighbouring frames are nearly the same, so delay 0 can lose by a hair without any slip. Seen on blackswan: -0.00005."""
    teacher = np.random.default_rng(0).normal(0, 1, (6, G, G, 64))
    teacher = teacher[:1] + 1e-4 * teacher
    assert C.reset_alignment(teacher.copy(), teacher)["ok"]


def test_raw_space_detects_standardised_values():
    teacher, keep, _ = video()
    other = video(seed=1)[0][12]
    assert C.raw_space(keep, other)["ok"]
    standardised = (keep - teacher.mean((0, 1, 2))) / teacher.std((0, 1, 2))
    assert not C.raw_space(standardised, other)["ok"]


def test_look_alignment_detects_a_slip_and_swapped_axes():
    teacher, keep, places = video()
    assert C.look_alignment(keep, places, S)["ok"]
    slipped = C.look_alignment(keep, np.roll(places, 1, axis=0), S)
    assert not slipped["ok"] and slipped["best_offset"] == 1
    swapped = C.look_alignment(keep, places[:, ::-1], S)
    assert not swapped["ok"] and swapped["best_swapped"]


def test_a_keep_output_that_lags_passes_the_look_check():
    teacher, keep, places = video()
    lagging = np.concatenate([keep[:1], keep[:-1]])         # the output shows each frame's look one frame late
    assert C.look_alignment(lagging, places, S)["best_offset"] == -1
    assert C.look_alignment(lagging, places, S)["ok"]


def test_stored_checks_are_judged_again_under_the_current_thresholds():
    near = {"delay_0": 0.7447, "delay_1": 0.7440, "delay_minus_1": 0.7447 + 0.0006, "ok": False}
    slipped = {"delay_0": 0.7347, "delay_1": 0.7347 + 0.0012, "delay_minus_1": 0.73, "ok": False}
    assert C.verdict("reset_alignment", near) and not C.verdict("reset_alignment", slipped)
    late = {"best_offset": -1, "best_swapped": False, "ok": False}
    assert C.verdict("look_alignment", late, "K=1") and C.verdict("look_alignment", late, "K=16") is None
    assert not C.verdict("look_alignment", {"best_offset": 0, "best_swapped": True, "ok": False}, "K=1")
    assert C.verdict("raw_space", {"ok": True})


def test_first_frames_equal_detects_a_state_leak():
    teacher, keep, _ = video()
    assert C.first_frames_equal(keep, keep.copy())["ok"]
    leaked = keep.copy()
    leaked[0] += 1e-3
    assert not C.first_frames_equal(keep, leaked)["ok"]


# The table's rules.

def test_conditions_name_what_the_row_departs_from():
    model = {"look_kind": "fixation", "train_policy_names": ["R-IID"], "train_on_video": False, "has_weights": True}
    assert "positions only" in site.conditions({"policy": "R-IID", "state": "reset"}, model)
    assert "not trained with" not in site.conditions({"policy": "R-IID", "state": "reset"}, model)
    assert "not trained with C2F sequences" in site.conditions({"policy": "C2F", "state": "reset"}, model)
    assert "consecutive frames" in site.conditions({"policy": "R-IID", "state": "keep"}, model)
    assert "partial sample 2/30" in site.conditions({"policy": "R-IID", "n_items": 2, "n_expected": 30}, model)
    assert site.conditions({}, {"has_weights": True}) == "none"
    assert "propagation setting" in site.conditions({"own_setting": True}, {"has_weights": True})


def test_a_failed_check_reaches_the_table():
    results = [{"checks": {"first_frames_equal": {"a": {"ok": False}, "b": {"ok": True}}, "raw_space": {"a": {"ok": True}}}}]
    assert site.check_failures(results) == {"first_frames_equal": (1, 2)}
    text = site.conditions({"check_failures": site.check_failures(results)}, {"has_weights": True})
    assert "check failed first_frames_equal 1/2" in text


def test_intervals_only_with_enough_videos():
    few = site.pair_difference({"a": (1.0, 1), "b": (2.0, 1)}, {"a": (0.0, 1), "b": (1.0, 1)})
    assert few["delta"] == 1.0 and "low" not in few
    many = {f"v{i}": (float(i), 1) for i in range(30)}
    found = site.pair_difference({k: (v + 2.0, 1) for k, (v, _) in many.items()}, many)
    assert abs(found["low"] - 2.0) < 1e-9 and abs(found["high"] - 2.0) < 1e-9
    assert site.pair_difference({"a": (1.0, 1)}, {"b": (1.0, 1)}) is None


def test_pair_difference_is_the_tables_object_average_and_skips_empty_videos():
    """The table weighs every object the same, so must the pair; a video without objects is not a 0."""
    video = lambda *scores: {"objects": {str(i): {"j": s / 100, "f": s / 100} for i, s in enumerate(scores)}}
    a = {"videos": {"x": video(90, 90, 90), "y": video(30), "z": video()}}
    b = {"videos": {"x": video(60, 60, 60), "y": video(30), "z": video()}}
    pa, pb = site.video_parts(a), site.video_parts(b)
    assert set(pa) == {"x", "y"}
    found = site.pair_difference(pa, pb)
    assert abs(found["delta"] - (300 / 4 - 210 / 4)) < 1e-9 and found["n"] == 2 and found["objects"] == 4     # 22.5; per-video means gave 15


def test_pairs_are_only_same_looks_rows():
    row = lambda state, model="m", policy="R-IID", budget="K=1": {"label": model, "model_id": model, "policy": policy, "budget": budget, "state": state, "head": "h", "per_video": {"a": (1.0, 1)}}
    assert [p["name"] for p in site.same_condition_pairs([row("keep"), row("reset")])] == ["m: keep − reset"]
    assert site.same_condition_pairs([row("keep"), row("reset", budget="K=4")]) == []
    assert [p["name"] for p in site.same_condition_pairs([row("keep"), row("keep", model="n")])] == ["m − n"]


# The model contract of SUBMISSION.md, section 2.

FAKE_MODEL = """
import torch

class Model:
    def run(self, scenes, fixations, counts, state=None, return_canvas=True, standardised=False):
        count = (0 if state is None else state) + fixations.shape[1]
        return {"features": torch.full((len(scenes), len(counts), 32, 32, 768), float(count)), "state": count}

def load(path, device="cuda"):
    return Model()
"""


def test_a_model_with_a_state_argument_is_driven_through_it(tmp_path):
    import torch

    from bench.job.adapter import Adapter

    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "fake_state_entry.py").write_text(FAKE_MODEL)
    adapter = Adapter(tmp_path, {"scene_px": S, "output_grid": G, "entry": "fake_state_entry"}, "cpu")
    state = adapter.start(1)
    assert state is None
    scene = torch.zeros((1, 3, S, S), dtype=torch.uint8)
    for expected in (1, 2, 3):
        state = adapter.look(state, scene, np.array([[10, 20]]))
        assert state == expected
        features = adapter.read(state)
        assert features.shape == (1, G, G, D) and features.dtype == torch.float32 and (features == expected).all()


# The depth head and the attentive probe, without their datasets.

def test_depth_head_turns_bins_into_metres_inside_the_range():
    import torch

    from bench.job import depth

    head = depth.LinearDepthHead(8).eval()
    output = head(torch.randn(2, G, G, 8), (48, 64))
    assert output.shape == (2, 48, 64) and float(output.min()) >= depth.MIN_DEPTH and float(output.max()) <= depth.MAX_DEPTH


def test_depth_rmse_uses_the_eigen_crop_and_valid_pixels():
    """Depth is scored on the frame's centre square: the Eigen crop's rows, and every column of the square, which lies inside its columns."""
    import torch

    from bench.job import depth

    assert depth.BOX == (80, 0, 560, 480) and depth.SQUARE == (480, 480)
    truth = torch.full((1, 480, 480), 2.0)
    truth[0, 100, 100] = 0.0                  # no reading here
    prediction = truth + 1.0
    prediction[0, 10, 0] = 100.0              # above the Eigen crop
    assert depth.image_rmse(prediction, truth).item() == pytest.approx(1.0)
    prediction[0, 200, 0] = 3.0 + 6.0         # the square's first column is scored
    assert depth.image_rmse(prediction, truth).item() > 1.0
    square = depth.eigen_mask((480, 480), "cpu")
    assert int(square.sum()) == (471 - 45) * 480 and bool(square[45, 0]) and not bool(square[44, 0]) and not bool(square[471, 479])
    whole = depth.eigen_mask((480, 640), "cpu", left=0, top=0)
    assert int(whole.sum()) == (471 - 45) * (601 - 41) and bool(whole[45, 41]) and not bool(whole[45, 40])


def test_ade_square_cuts_the_image_and_its_labels_alike():
    from bench.job import segmentation

    image = Image.fromarray(np.tile(np.arange(683, dtype=np.uint8)[None, :, None], (512, 1, 3)))
    label = Image.fromarray(np.tile((np.arange(683) // 100).astype(np.uint8)[None], (512, 1)))
    cut_image, cut_label = segmentation.cut(image, label, square=True)
    assert cut_image.size == cut_label.size == (512, 512)
    assert np.asarray(cut_image)[0, 0, 0] == 85 and np.asarray(cut_label)[0, 0] == 0 and np.asarray(cut_label)[0, 511] == 5    # columns 85..596
    assert segmentation.cut(image, label, square=False) == (image, label)


def test_sig_loss_warms_up_without_the_variance_term():
    import torch

    from bench.job import depth

    truth = torch.tensor([1.0, 2.0, 4.0, 8.0])
    prediction = truth * torch.tensor([1.0, 1.5, 0.5, 1.2])
    valid = torch.ones(4, dtype=torch.bool)
    assert depth.sig_loss(prediction, truth, valid, True) < depth.sig_loss(prediction, truth, valid, False)
    assert depth.sig_loss(truth, truth, valid, False).item() == pytest.approx(0.0, abs=1e-6)


def test_attentive_probe_shapes_and_gradients():
    import torch

    from bench.job import action

    probe = action.AttentiveProbe(768, 174)
    assert sum(1 for _ in probe.blocks) == 4
    tokens = torch.randn(2, action.TOKENS, 768)
    positions = torch.rand(2, action.TOKENS, 3)
    logits, attention = probe(tokens, positions, want_attention=True)
    assert logits.shape == (2, 174) and attention.shape == (2, action.TOKENS)
    assert attention.sum(1).detach().numpy() == pytest.approx([1.0, 1.0], abs=1e-4)
    logits.sum().backward()
    assert probe.head.weight.grad is not None and probe.blocks[0].query_key_value.weight.grad is not None


def test_rope_changes_with_position_and_each_head_rotates_its_own_way():
    import torch

    from bench.job import action

    rope = action.FactorizedRope(action.HEADS, action.WIDTH // action.HEADS)
    positions = torch.rand(1, 8, 3)
    sin, cos = rope.phases(positions)
    assert sin.shape == (1, action.HEADS, 8, 3 * rope.pairs)
    assert (sin ** 2 + cos ** 2).numpy() == pytest.approx(1.0, abs=1e-5)
    assert not torch.allclose(sin[0, 0], sin[0, 1])
    time_only = positions.clone()
    time_only[..., 0] += 0.1
    moved, _ = rope.phases(time_only)
    assert torch.allclose(moved[..., rope.pairs:], sin[..., rope.pairs:]), "changing time leaves the spatial phases alone"


def test_tracking_cuts_the_same_centre_square_from_frames_and_masks(tmp_path):
    """A wide frame: the model's scene, the teacher's input and the scored masks all come from the same centred square, and an object
    beyond it leaves the task."""
    from bench.job import tracking
    from bench.job.adapter import Adapter

    frame = np.zeros((240, 427, 3), np.uint8)
    frame[:, 93:333] = 200                       # the centre square of 427 x 240 is columns 93..332
    mask = np.zeros((240, 427), np.uint8)
    mask[100:140, 150:200] = 1                   # inside the square
    mask[100:140, 10:60] = 2                     # outside it
    Image.fromarray(mask, "P").save(tmp_path / "00000.png")
    assert tracking.crop_box(427, 240) == (93, 0, 333, 240)
    cut = tracking.load_masks([tmp_path / "00000.png"])[0]
    assert cut.shape == (240, 240) and set(np.unique(cut)) == {0, 1}
    holder = Adapter.__new__(Adapter)
    holder.scene_px, holder.filter = 64, Image.BOX
    scene = holder.centre_square(Image.fromarray(frame)).numpy()
    assert scene.shape == (3, 64, 64) and scene.min() == 200


def test_ssv2_crops_are_square_in_training_and_inference():
    import random

    from bench.job import action

    assert action.crop_box(240, 427, None) == (0, 93, 240, 240)
    rng = random.Random(0)
    for _ in range(2000):
        top, left, h, w = action.crop_box(240, 427, rng)
        assert h == w and 0.4 * 240 ** 2 - 240 <= h * w <= 240 ** 2 and 0 <= top <= 240 - h and 0 <= left <= 427 - w


def test_a_window_model_gets_the_window_side_with_each_look():
    from bench.job.adapter import Adapter

    looks = np.array([[0.0, 0.0, 1.0], [0.5, -0.5, 0.25]], dtype=np.float32)
    point, window = Adapter.__new__(Adapter), Adapter.__new__(Adapter)
    point.scene_px, point.window = 512, False
    window.scene_px, window.window = 512, True
    assert point.places(looks).tolist() == [[256, 256], [128, 384]] and point.places(looks).dtype == np.int64
    assert window.places(looks).tolist() == [[256.0, 256.0, 1.0], [128.0, 384.0, 0.25]]


def test_u_iid_looks_cover_the_scene_evenly_and_r_iid_crowds_the_middle():
    """U-IID draws uniform places; R-IID keeps CanViT's window inside the scene."""
    u = np.concatenate([policies.sequence("U-IID", 21, "t", f"s{i}", 0) for i in range(500)])
    r = np.concatenate([policies.sequence("R-IID", 21, "t", f"s{i}", 0) for i in range(500)])
    middle = lambda looks: float(np.mean((abs(looks[:, 0]) < 0.5) & (abs(looks[:, 1]) < 0.5)))
    assert abs(middle(u) - 0.25) < 0.02 and middle(r) > 0.55
    assert abs(u[:, :2]).max() > 0.99 and abs(r[:, :2]).max() < 0.96


def test_a_model_handed_over_without_exported_maps_passes_bench_add(tmp_path):
    """SUBMISSION.md section 2: exported maps are optional; without them the first check is skipped, not failed."""
    (tmp_path / "outputs").mkdir()
    (tmp_path / "outputs" / "meta.json").write_text("{}")
    checks, found = validate.validate_export(tmp_path, RECORD, None)
    assert not validate.failed(checks) and found == {} and checks[0].name == "exported maps"


def test_a_models_heads_train_on_the_looks_it_was_trained_with():
    """A model trained with U-IID has its heads trained and selected on U-IID; CanViT keeps its paper recipe."""
    assert policies.head_policies({"train_policy_names": ["U-IID"]}) == ("U-IID", "U-IID")
    assert policies.head_policies({"train_policy_names": ["F-IID", "R-IID"]}) == ("R-IID", "F-IID")
    rng = np.random.default_rng(0)
    assert len(policies.draw("U-IID", rng)) == 3 and len(policies.draw("R-IID", rng)) == 3


def test_a_handed_over_model_without_exported_maps_gets_a_record(tmp_path):
    """SUBMISSION.md section 2 with no outputs/index.csv: the record is built from meta.json and the checkpoint (bench add once
    crashed here, found by a submitter without context)."""
    import hashlib

    from bench import record

    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "checkpoint.pt").write_bytes(b"weights")
    (tmp_path / "outputs").mkdir()
    (tmp_path / "outputs" / "meta.json").write_text(json.dumps({"run": "r", "step": 5, "scene_px": 64, "output_grid": 32, "look_kind": "fixation", "tokens_per_look": 160}))
    rec = record.build(tmp_path, "cluster:/x/r", {})
    assert rec["model_id"] == f"r@5~{hashlib.sha256(b'weights').hexdigest()[:8]}" and rec["route"] == "model"
    (tmp_path / "model" / "checkpoint.pt").unlink()
    with pytest.raises(SystemExit, match="nothing to identify the model by"):
        record.build(tmp_path, "cluster:/x/r", {})


STATE_MODEL = """
import torch

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.look_layer = torch.nn.Linear(4096, 4096, bias=False)      # 16,777,216 multiply-adds a look
        self.read_layer = torch.nn.Linear(4096, 768, bias=False)       # 3,145,728 multiply-adds a read

    def run(self, scenes, fixations, counts, state=None, return_canvas=True, standardised=False):
        x = torch.ones(len(scenes), 4096) if state is None else state
        features = []
        for g in range(fixations.shape[1]):
            x = self.look_layer(x)
            if g + 1 in counts:
                features.append(self.read_layer(x)[:, None, None, :].expand(-1, 32, 32, -1))
        return {"features": torch.stack(features, 1), "state": x}

class Holder:      # what a submitter's load() may return: an object holding the module
    def __init__(self):
        self.net = Model()

    def run(self, *args, **kwargs):
        return self.net.run(*args, **kwargs)

def load(path, device="cuda"):
    return Holder()
"""


def test_flops_of_a_run_with_state_separate_a_look_from_the_read(tmp_path):
    """A model whose run() takes the state is counted over 1 and 4 looks with one read each, so the read is not charged every look."""
    from bench.job import flops
    from bench.job.adapter import Adapter

    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "fake_flops_entry.py").write_text(STATE_MODEL)
    adapter = Adapter(tmp_path, {"scene_px": S, "output_grid": G, "entry": "fake_flops_entry"}, "cpu")
    found = flops.measure(adapter)
    assert found["per_look"] == round(2 * 4096 * 4096 / 1e9, 3) and found["read"] == round(2 * 4096 * 768 / 1e9, 3)
    assert flops.parameter_count(adapter.model) == 4096 * 4096 + 4096 * 768


MASKED_MODEL = """
import torch
import torch.nn.functional as F

class Model(torch.nn.Module):
    def __init__(self, masked):
        super().__init__()
        self.masked = masked
        self.proj = torch.nn.Linear(8, 8)

    def run(self, scenes, fixations, counts, state=None, return_canvas=True, standardised=False):
        B = len(scenes)
        x = torch.ones(B, 1, 6, 8)
        keep = torch.ones(B, 1, 1, 6, dtype=torch.bool)
        if self.masked:
            keep[..., 4:] = False                          # two tokens computed, then masked for every query
        features = []
        for g in range(fixations.shape[1]):
            x = F.scaled_dot_product_attention(self.proj(x), x, x, attn_mask=keep)
            if g + 1 in counts:
                features.append(torch.zeros(B, 32, 32, 768))
        return {"features": torch.stack(features, 1), "state": x}

def load(path, device="cuda"):
    return Model(MASKED)
"""


def test_a_model_that_computes_masked_tokens_and_has_no_cut_stops_its_jobs(tmp_path):
    """SUBMISSION.md section 2, enforced when a job loads the model: a key masked for every query is a token computed and ignored; with no
    cut for the code, the job stops; a model that masks nothing passes."""
    from bench.job.adapter import Adapter

    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "fake_masked_entry.py").write_text(MASKED_MODEL.replace("MASKED)", "True)"))
    with pytest.raises(SystemExit, match="computes up to 2 tokens it masks out"):
        Adapter(tmp_path, {"scene_px": S, "output_grid": G, "entry": "fake_masked_entry"}, "cpu")
    (tmp_path / "code" / "fake_open_entry.py").write_text(MASKED_MODEL.replace("MASKED)", "False)"))
    assert Adapter(tmp_path, {"scene_px": S, "output_grid": G, "entry": "fake_open_entry"}, "cpu").tokens == {"masked_keys": 0, "cut": None}


PLACE_MODEL = STATE_MODEL.replace("""            x = self.look_layer(x)
""", """            for _ in range(1 + int(fixations[0, g, 0]) // (SCENE // 2)):      # a look in the right half costs twice one in the left
                x = self.look_layer(x)
""").replace("import torch\n", "import torch\nSCENE = %d\n")


def test_flops_average_a_look_over_each_policys_sequences_and_measure_the_read_alone(tmp_path):
    """A look whose cost depends on where it falls is charged per look policy, as the mean over that policy's fixed sequences; the read
    comes from a run with a read after every look, so a heavy first look does not leak into it."""
    from bench import policies
    from bench.job import flops
    from bench.job.adapter import Adapter

    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "fake_place_entry.py").write_text(PLACE_MODEL % S)
    adapter = Adapter(tmp_path, {"scene_px": S, "output_grid": G, "entry": "fake_place_entry"}, "cpu")
    found = flops.measure(adapter)
    look, read = 2 * 4096 * 4096 / 1e9, 2 * 4096 * 768 / 1e9
    assert found["read"] == round(read, 3)
    for policy in policies.POLICIES:
        repeats = [1 + int(x) // (S // 2) for i in range(flops.COST_SEQUENCES) for x in flops.cost_places(adapter, policy, i)[0, :, 0]]
        assert found["policies"][policy]["per_look"] == pytest.approx(look * np.mean(repeats), abs=2e-3)
    assert found["per_look"] == found["policies"]["R-IID"]["per_look"]
    assert found["policies"]["RFS"]["per_look"] == pytest.approx(2 * look, abs=2e-3)      # the full scene's look sits at the centre
