"""The viewer's files, built from a small synthetic result: what the page can ask for, and what it may not."""
from __future__ import annotations

import base64
import io
import json
import os
import time

import numpy as np
from PIL import Image
import pytest

from bench import config, record, site, view, viewer_data

KEY = "m_1"
MODEL = "m@1~abcdef12"
FRAMES, GRID = 12, 32
VIDEO = "clip"
EPISODE = {"kind": "glances", "warmup_max": 8, "graded": 8, "stay": 0.3, "policy": "R-IID"}      # the model's training episodes
RECORD = {"model_id": MODEL, "name": "m", "step": 1, "model_key": KEY, "scene_px": 1280, "look_kind": "fixation", "tokens_per_look": 172, "fovea_px": 128, "has_weights": True, "train_policy_names": ["R-IID"], "train_on_video": False,
          "train_episode": EPISODE}
HEAD_EPISODE = {"kind": "longest", "train": EPISODE, "source": "output", "layer_norm": False}      # the standard heads' episodes of RECORD


def png(height=240, width=427) -> bytes:
    return view.palette_png(np.zeros((height, width), np.uint8), [view.FIRST])


def tracking_arrays(labels: np.ndarray) -> dict:
    boundary = [png() for _ in range(FRAMES)]
    context = np.zeros((1, GRID * GRID, 5), np.uint8)
    context[0, :, 1:] = 1                                    # the last four picks come from the second source
    cell = np.zeros((1, GRID * GRID, 5), np.uint16)
    cell[0, 5, 0] = 16 * GRID + 16                            # cell 5's first pick is the centre of the first frame
    return {
        "labels": labels, "feature_rgb": np.zeros((FRAMES, GRID, GRID, 3), np.uint8), "change": np.full(FRAMES - 1, 0.1, np.float32),
        "boundary_bytes": np.frombuffer(b"".join(boundary), np.uint8), "boundary_sizes": np.array([len(b) for b in boundary]),
        "j_frames": json.dumps({"1": [0.5] * (FRAMES - 2)}), "f_frames": json.dumps({"1": [0.25] * (FRAMES - 2)}),
        "explain_frames": np.array([8]), "explain_sources": json.dumps([[0, 7]]), "explain_context": context, "explain_cell": cell, "explain_weight": np.full((1, GRID * GRID, 5), 51, np.uint8),
    }


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("BENCH_ROOT", str(tmp_path))
    monkeypatch.setenv("RERUN_TELEMETRY_ENABLED", "false")
    (tmp_path / "models" / MODEL).mkdir(parents=True)
    (tmp_path / "models" / MODEL / "model.json").write_text(json.dumps(RECORD))
    results = tmp_path / "results" / MODEL / "davis"
    truth = np.zeros((FRAMES, 120, 214), np.uint8)
    truth[:, 61, 110] = 1                                     # the centre of grid cell (16, 16) at 214 x 120 is the object
    buffer = io.BytesIO()
    Image.new("RGB", view.FRAME_SIZE).save(buffer, "JPEG")      # the drawing takes the frame size from the first frame
    frame_bytes = [buffer.getvalue()] * FRAMES
    (results / "shared").mkdir(parents=True)
    np.savez_compressed(results / "shared" / f"{VIDEO}.npz", frame_bytes=np.frombuffer(b"".join(frame_bytes), np.uint8), frame_sizes=np.array([len(b) for b in frame_bytes]), truth=truth, object_ids=np.array([1]),
                        **tracking_arrays(np.zeros((FRAMES, 120, 214), np.uint8)))
    for state, value in (("keep", 37.5), ("reset", 40.0)):
        folder = results / f"R-IID_K1_v0_{state}"
        (folder / "page").mkdir(parents=True)
        np.savez_compressed(folder / "page" / f"{VIDEO}.npz", looks=np.zeros((FRAMES, 1, 3), np.float32), scene_px=1280, cosine=np.ones(FRAMES, np.float32), **tracking_arrays(np.zeros((FRAMES, 120, 214), np.uint8)))
        (folder / "result.json").write_text(json.dumps({"task": "davis", "scene": "centre square", "objects_rule": "given at the first frame it occupies a cell of the 32 x 32 grid", "policy": "R-IID", "budget": "K=1", "state": state, "head": "default", "value": value, "n_items": 1, "n_expected": 30, "own_setting": False,
                                                        "videos": {VIDEO: {"objects": {"1": {"j": 0.5, "f": 0.25}}, "ms_per_look": 1.0}}, "checks": {}, "ms_per_look": 1.0}))
    own = results / "R-IID_K1_v0_keep_own_row"
    own.mkdir()
    (own / "result.json").write_text(json.dumps({"task": "davis", "scene": "centre square", "objects_rule": "given at the first frame it occupies a cell of the 32 x 32 grid", "policy": "R-IID", "budget": "K=1", "state": "keep", "head": "own", "value": 38.0, "n_items": 1, "n_expected": 30, "own_setting": True,
                                                 "videos": {VIDEO: {"objects": {"1": {"j": 0.5, "f": 0.3}}, "ms_per_look": 1.0}}, "checks": {}, "ms_per_look": 1.0}))
    return tmp_path


def test_scan_lists_models_settings_and_sample_scores(root):
    found = viewer_data.scan([RECORD])
    assert set(found["davis"]["models"][KEY]["settings"]) == {"R_IID_K1_v0_keep", "R_IID_K1_v0_reset"}
    assert found["davis"]["models"][KEY]["settings"]["R_IID_K1_v0_keep"]["label"] == "R-IID K=1 keep"
    assert found["davis"]["samples"] == [{"id": VIDEO, "scores": {f"{KEY}__R_IID_K1_v0_keep": 37.5, f"{KEY}__R_IID_K1_v0_reset": 37.5}}]
    assert not found["ade"]["models"] and set(found) == {"davis", "davis_whole", "ytvos", "ytvos_whole", "mose", "mose_whole", "ade", "ade_square", "imagenet", "imagenet_whole", "nyu", "nyu_whole", "ssv2", "ssv2_whole",
                                                       "tapvid", "tapvid_whole", "navi", "navi_square", "spair", "spair_square"}


def test_table_rows_lead_to_their_own_page_in_the_viewer(root):
    rows = site.model_rows([RECORD])["davis"]
    urls = {(row["state"], row["own_setting"]): row["viewer_url"] for row in rows}
    assert urls[("keep", False)] == f"viewer.html?task=davis&model={KEY}&row=R_IID_K1_v0_keep"
    assert urls[("reset", False)] == f"viewer.html?task=davis&model={KEY}&row=R_IID_K1_v0_reset"
    assert urls[("keep", True)] == urls[("keep", False)], "a row with the model's own setting shares the default setting's page"


def test_the_site_has_no_check_or_explanation_pages(root):
    index = site.build()
    assert "checks" not in index and "check_references" not in index
    assert not (config.site_dir() / "explain").exists()
    assert (config.site_dir() / "style.css").stat().st_size > 0
    for name in ("bench.js", "viewer.js"):
        text = (config.site_dir() / name).read_text()
        assert "explain/" not in text and "sa1b_check" not in text and "registration check" not in text


def test_files_are_built_on_request(root):
    viewer_data.ensure(f"rrd/davis/base/{VIDEO}.rrd")
    assert view.base_path("davis", VIDEO).stat().st_size > 0
    viewer_data.ensure(f"rrd/davis/layers/{KEY}__R_IID_K1_v0_keep/{VIDEO}.rrd")
    assert view.layer_path("davis", KEY, "R_IID_K1_v0_keep", VIDEO).stat().st_size > 0
    viewer_data.ensure(f"layouts/davis/{KEY}__R_IID_K1_v0_keep.rbl")
    assert (config.site_dir() / "layouts" / "davis" / f"{KEY}__R_IID_K1_v0_keep.rbl").stat().st_size > 0
    viewer_data.ensure(f"layouts/davis/{KEY}__R_IID_K1_v0_keep__and__{KEY}__R_IID_K1_v0_reset.rbl")
    viewer_data.ensure(f"rrd/davis/frames/{VIDEO}/3.jpg")
    assert (view.dataset_dir("davis") / "frames" / VIDEO / "3.jpg").read_bytes()[:2] == b"\xff\xd8"


def test_opening_twice_works(root):
    for path in (f"layouts/davis/{KEY}__R_IID_K1_v0_keep.rbl", f"rrd/davis/panel/{KEY}__R_IID_K1_v0_keep/{VIDEO}.json", f"rrd/davis/base/{VIDEO}.rrd"):
        viewer_data.ensure(path)
        viewer_data.ensure(path)


def test_no_stray_temporary_recordings(root):
    viewer_data.ensure(f"rrd/davis/base/{VIDEO}.rrd")
    assert [p.name for p in view.base_path("davis", VIDEO).parent.iterdir()] == [f"{VIDEO}.rrd"]


def test_panel_holds_scores_and_evidence(root):
    viewer_data.ensure(f"rrd/davis/panel/{KEY}__R_IID_K1_v0_keep/{VIDEO}.json")
    panel = json.loads((view.dataset_dir("davis") / "panel" / f"{KEY}__R_IID_K1_v0_keep" / f"{VIDEO}.json").read_text())
    assert panel["values"] == list(range(FRAMES)) and panel["objects"] == [1]
    assert panel["model"]["jf"] == pytest.approx(37.5) and panel["teacher"]["j"] == pytest.approx(50.0)
    assert panel["own_setting"]["jf"] == pytest.approx(40.0)
    explain = panel["explain"]
    assert explain["frames"] == [8] and explain["sources"] == [[0, 7]]
    label = np.frombuffer(base64.b64decode(explain["label"]), np.uint8).reshape(1, GRID * GRID, 5)
    assert label[0, 5, 0] == 1, "cell 5's first pick reads the truth at the first frame's centre cell"
    assert label[0, 5, 1] == 0, "the later picks read the model's mask, which is empty"


def test_a_newer_result_rebuilds_the_file(root):
    target = view.layer_path("davis", KEY, "R_IID_K1_v0_keep", VIDEO)
    viewer_data.ensure(f"rrd/davis/layers/{KEY}__R_IID_K1_v0_keep/{VIDEO}.rrd")
    first = target.stat().st_mtime_ns
    viewer_data.ensure(f"rrd/davis/layers/{KEY}__R_IID_K1_v0_keep/{VIDEO}.rrd")
    assert target.stat().st_mtime_ns == first, "a fresh file is not written again"
    page = root / "results" / MODEL / "davis" / "R-IID_K1_v0_keep" / "page" / f"{VIDEO}.npz"
    later = time.time() + 5
    os.utime(page, (later, later))
    viewer_data.ensure(f"rrd/davis/layers/{KEY}__R_IID_K1_v0_keep/{VIDEO}.rrd")
    assert target.stat().st_mtime_ns != first


@pytest.mark.parametrize("path", [
    f"rrd/davis/layers/{KEY}__nothing/{VIDEO}.rrd",
    f"rrd/davis/layers/nobody__R_IID_K1_v0_keep/{VIDEO}.rrd",
    "rrd/davis/base/missing.rrd",
    "rrd/davis/../../secret.rrd",
    "layouts/ytvos/a__b.rbl",
])
def test_what_has_no_data_is_refused(root, path):
    with pytest.raises(viewer_data.NotFound):
        viewer_data.ensure(path)


def test_overlap_categories():
    truth = np.array([[1, 1, 0, 0, 1]])
    prediction = np.array([[1, 0, 1, 0, 2]])
    assert view.overlap_categories(prediction, truth).tolist() == [[1, 3, 2, 0, 2]]


def test_right_and_wrong_leaves_unlabelled_pixels_out():
    truth = np.array([[1, 2, 0]])
    prediction = np.array([[1, 3, 3]])
    assert view.right_and_wrong(prediction, truth).tolist() == [[1, 2, 0]]


REFERENCE = "canvit_b_released"


@pytest.fixture
def classified(root):
    """A reference model with one classification page, as the ImageNet job writes them."""
    (root / "models" / REFERENCE).mkdir()
    (root / "models" / REFERENCE / "model.json").write_text(json.dumps(record.REFERENCES[REFERENCE]))
    results = root / "results" / REFERENCE / "imagenet"
    (results / "shared").mkdir(parents=True)
    jpeg = np.frombuffer(b"\xff\xd8\xff\xd9", np.uint8)
    np.savez_compressed(results / "shared" / "photo.npz", original_jpeg=jpeg, scene_jpeg=jpeg, label=7, feature_rgb=np.zeros((GRID, GRID, 3), np.uint8), top5_ids=np.arange(5), top5_shares=np.full(5, 0.2), right_share=0.9)
    (results / "classes.json").write_text(json.dumps([f"class {i}" for i in range(1000)]))
    folder = results / "C2F_v0"
    (folder / "page").mkdir(parents=True)
    reads = np.arange(1, 22)
    np.savez_compressed(folder / "page" / "photo.npz", looks=np.tile(np.array([0.0, 0.0, 1.0], np.float32), (21, 1)), reads=reads, label=7, feature_rgb=np.zeros((21, GRID, GRID, 3), np.uint8), cosine_map=np.ones((21, GRID, GRID), np.float16),
                        cosine=np.ones(21), cls_cosine=np.ones(21), top5_ids=np.zeros((21, 5), int), top5_shares=np.full((21, 5), 0.2), right_share=np.linspace(0, 1, 21))
    (folder / "result.json").write_text(json.dumps({"task": "imagenet", "policy": "C2F", "budget": "21", "state": None, "head": "readout", "value": 80.0, "curve": [[n, 80.0] for n in reads.tolist()], "n_items": 2000, "n_expected": 50000, "page_scores": {"photo": 100.0}, "teacher_same_samples": 85.0}))
    return root


def test_a_reference_model_is_one_model_row_scored_through_its_own_heads(classified):
    """The released CanViT-B is scored as a submitted model is, one row of the model table, but its heads are its authors': its released
    ImageNet head is its score, a head name it does not declare is not, and a paper row never links to this system's runs."""
    results = classified / "results" / REFERENCE / "imagenet" / "C2F_v0" / "result.json"
    result = json.loads(results.read_text())
    results.write_text(json.dumps({**result, "head": "released readout with the teacher's classifier", "n_items": 50000}))
    index = site.build()
    assert REFERENCE in [m["model_id"] for m in index["models"]] and REFERENCE in index["viewer"]["imagenet"]["models"]
    rows = [row for row in index["tasks"]["imagenet"]["rows"] if row.get("model_id") == REFERENCE]
    assert len(rows) == 1 and rows[0]["roles"] == ["best"] and rows[0]["is_reference"] and rows[0]["viewer_url"]      # C2F: not a CanViT training policy
    assert not any(row.get("viewer_url") for row in index["tasks"]["imagenet"]["rows"] if row.get("kind") == "paper")
    results.write_text(json.dumps({**result, "head": "teacher classifier", "n_items": 50000}))      # not its own head: never shown
    assert not [row for row in site.build()["tasks"]["imagenet"]["rows"] if row.get("model_id") == REFERENCE]


def test_classification_files_are_built_on_request(classified):
    viewer_data.ensure("rrd/imagenet/base/photo.rrd")
    viewer_data.ensure(f"rrd/imagenet/layers/{REFERENCE}__C2F_v0/photo.rrd")
    viewer_data.ensure(f"layouts/imagenet/{REFERENCE}__C2F_v0.rbl")
    viewer_data.ensure(f"rrd/imagenet/panel/{REFERENCE}__C2F_v0/photo.json")
    panel = json.loads((view.dataset_dir("imagenet") / "panel" / f"{REFERENCE}__C2F_v0" / "photo.json").read_text())
    assert panel["values"] == list(range(1, 22)) and panel["label_id"] == 7 and panel["classes"][7] == "class 7"


def test_a_window_model_uses_each_looks_own_side():
    assert viewer_data.fovea_share(record.REFERENCES[REFERENCE]) is None
    assert viewer_data.fovea_share({"look_kind": "fixation", "fovea_px": 128, "scene_px": 1280}) == 0.1


def test_depth_files_are_built_on_request(root):
    results = root / "results" / MODEL / "nyu"
    (results / "shared").mkdir(parents=True)
    jpeg = np.frombuffer(b"\xff\xd8\xff\xd9", np.uint8)
    small = np.full((120, 160), 40, np.uint8)
    np.savez_compressed(results / "shared" / "room.npz", original_jpeg=jpeg, scene_jpeg=jpeg, truth=small, mask=small, depth=small, error=small, rmse=0.4, bins=np.zeros((GRID * GRID, 32), np.uint8), feature_rgb=np.zeros((GRID, GRID, 3), np.uint8))
    folder = results / "C2F_v0"
    (folder / "page").mkdir(parents=True)
    np.savez_compressed(folder / "page" / "room.npz", looks=np.zeros((21, 3), np.float32), reads=np.arange(1, 22), bin_reads=np.array([1, 5, 10, 21]), feature_rgb=np.zeros((21, GRID, GRID, 3), np.uint8), cosine_map=np.ones((21, GRID, GRID), np.float16), cosine=np.ones(21),
                        depth=np.zeros((21, 120, 160), np.uint8), error=np.zeros((21, 120, 160), np.uint8), rmse=np.full(21, 0.5), bins=np.zeros((4, GRID * GRID, 32), np.uint8))
    (results / "depth_heads.json").write_text(json.dumps({"steps": 38400, "train_scene": "original to scene", "episode": HEAD_EPISODE}))
    (folder / "result.json").write_text(json.dumps({"task": "nyu", "scene": "centre square", "teacher_input": "the frame's centre square, bilinear to 512 px", "policy": "C2F", "budget": "21", "state": None, "head": "per-model head", "value": 0.5, "curve": [[n, 0.5] for n in range(1, 22)], "n_items": 32, "n_expected": 654, "page_scores": {"room": 0.5}, "teacher_same_samples": 0.4}))
    assert viewer_data.scan([RECORD])["nyu"]["models"][KEY]["settings"]["C2F_v0"]["label"] == "C2F 21 per-model head"
    viewer_data.ensure("rrd/nyu/base/room.rrd")
    viewer_data.ensure(f"rrd/nyu/layers/{KEY}__C2F_v0/room.rrd")
    viewer_data.ensure(f"layouts/nyu/{KEY}__C2F_v0.rbl")
    viewer_data.ensure(f"rrd/nyu/panel/{KEY}__C2F_v0/room.json")
    panel = json.loads((view.dataset_dir("nyu") / "panel" / f"{KEY}__C2F_v0" / "room.json").read_text())
    assert panel["bin_reads"] == [1, 5, 10, 21] and panel["teacher_rmse"] == pytest.approx(0.4)


def test_licensed_viewer_files_are_readable_by_their_owner_alone(root):
    results = root / "results" / MODEL / "ssv2"
    (results / "shared").mkdir(parents=True)
    frames = [b"\xff\xd8\xff\xd9"] * 16
    np.savez_compressed(results / "shared" / "12345.npz", frame_bytes=np.frombuffer(b"".join(frames), np.uint8), frame_sizes=np.array([4] * 16), label=3, feature_rgb=np.zeros((16, 16, 16, 3), np.uint8), attention=np.zeros((16, 16, 16), np.float16),
                        top5_ids=np.arange(5), top5_shares=np.full(5, 0.2), right_share=0.5, template="Moving something up", object="a cup")
    (results / "classes.json").write_text(json.dumps([f"action {i}" for i in range(174)]))
    folder = results / "R-IID_K1_v0_keep"
    (folder / "page").mkdir(parents=True)
    np.savez_compressed(folder / "page" / "12345.npz", looks=np.zeros((16, 1, 3), np.float32), label=3, feature_rgb=np.zeros((16, 16, 16, 3), np.uint8), attention=np.zeros((16, 16, 16), np.float16), top5_ids=np.arange(5), top5_shares=np.full(5, 0.2), right_share=0.4)
    (folder / "result.json").write_text(json.dumps({"task": "ssv2", "scene": "centre square", "model_scene": "original to scene", "probe_view": "square", "policy": "R-IID", "budget": "K=1", "state": "keep", "head": "teacher attentive probe", "value": 10.0, "n_items": 64, "n_expected": 24777, "page_scores": {"12345": 40.0}, "teacher_same_samples": 40.0}))
    viewer_data.ensure("rrd/ssv2/base/12345.rrd")
    viewer_data.ensure(f"rrd/ssv2/layers/{KEY}__R_IID_K1_v0_keep/12345.rrd")
    viewer_data.ensure(f"layouts/ssv2/{KEY}__R_IID_K1_v0_keep.rbl")
    viewer_data.ensure(f"rrd/ssv2/panel/{KEY}__R_IID_K1_v0_keep/12345.json")
    assert (view.dataset_dir("ssv2").stat().st_mode & 0o777) == 0o700
    panel = json.loads((view.dataset_dir("ssv2") / "panel" / f"{KEY}__R_IID_K1_v0_keep" / "12345.json").read_text())
    assert panel["values"] == list(range(16)) and panel["template"] == "Moving something up"


def test_rows_of_the_models_own_action_probe_sit_with_the_teachers(root):
    """Ssv2_own holds the rows read through the model's own probe; before the teacher job ends its clip file has no teacher prediction."""
    results = root / "results" / MODEL / "ssv2_own"
    (results / "shared").mkdir(parents=True)
    frames = [b"\xff\xd8\xff\xd9"] * 16
    np.savez_compressed(results / "shared" / "12345.npz", frame_bytes=np.frombuffer(b"".join(frames), np.uint8), frame_sizes=np.array([4] * 16), label=3, feature_rgb=np.zeros((16, 16, 16, 3), np.uint8), template="Moving something up", object="a cup")
    (results / "classes.json").write_text(json.dumps([f"action {i}" for i in range(174)]))
    folder = results / "R-IID_K1_v0_keep_own"
    (folder / "page").mkdir(parents=True)
    np.savez_compressed(folder / "page" / "12345.npz", looks=np.zeros((16, 1, 3), np.float32), label=3, feature_rgb=np.zeros((16, 16, 16, 3), np.uint8), attention=np.zeros((16, 16, 16), np.float16), top5_ids=np.arange(5), top5_shares=np.full(5, 0.2), right_share=0.4)
    (results / "attentive_probe_own.json").write_text(json.dumps({"epochs": 20, "train_crop": "square", "train_scene": "original to scene", "train_view": "square", "episode": HEAD_EPISODE}))
    (folder / "result.json").write_text(json.dumps({"task": "ssv2", "scene": "centre square", "model_scene": "original to scene", "probe_view": "square", "policy": "R-IID", "budget": "K=1", "state": "keep", "head": "model attentive probe", "value": 12.0, "n_items": 64, "n_expected": 24777, "page_scores": {"12345": 40.0}, "teacher_same_samples": None}))
    found = viewer_data.scan(record.all_records())
    assert found["ssv2"]["models"][KEY]["settings"]["R_IID_K1_v0_keep_own"]["label"] == "R-IID K=1 keep model attentive probe"
    viewer_data.ensure("rrd/ssv2/base/12345.rrd")
    viewer_data.ensure(f"rrd/ssv2/layers/{KEY}__R_IID_K1_v0_keep_own/12345.rrd")
    viewer_data.ensure(f"rrd/ssv2/panel/{KEY}__R_IID_K1_v0_keep_own/12345.json")
    panel = json.loads((view.dataset_dir("ssv2") / "panel" / f"{KEY}__R_IID_K1_v0_keep_own" / "12345.json").read_text())
    assert panel["teacher_top5_ids"] is None and panel["head"] == "model attentive probe"
    rows = site.model_rows(record.all_records())["ssv2"]
    assert rows[0]["head"] == "model attentive probe" and rows[0]["viewer_url"].endswith("row=R_IID_K1_v0_keep_own")


def test_a_model_opens_at_the_policy_it_was_trained_with():
    """C2F scores higher here, but the model never saw C2F in training: it opens at its training policy, its protocol head, view 0."""
    settings = {
        "C2F_v0_canvas": {"policy": "C2F", "head": "canvas probe", "view": 0, "value": 30.0},
        "R_IID_v0_canvas": {"policy": "R-IID", "head": "canvas probe", "view": 0, "value": 27.0},
        "R_IID_v0": {"policy": "R-IID", "head": "teacher head", "view": 0, "value": 28.0},
        "R_IID_v1_canvas": {"policy": "R-IID", "head": "canvas probe", "view": 1, "value": 29.0},
    }
    assert viewer_data.default_setting("ade", settings, {"train_policy_names": ["R-IID"]}) == "R_IID_v0_canvas"
    assert viewer_data.default_setting("ade", settings, {}) == "C2F_v0_canvas"
    depth = {"R_IID_v0": {"policy": "R-IID", "head": "per-model head", "view": 0, "value": 0.7}, "F2C_v0": {"policy": "F2C", "head": "per-model head", "view": 0, "value": 0.6}}
    assert viewer_data.default_setting("nyu", depth, {}) == "F2C_v0"      # lower is better


def test_stop_clears_a_file_left_by_a_bench_open_that_is_gone(root, capsys):
    from bench import opening

    (config.bench_root() / ".open_9999.pid").write_text("999999999\n")
    opening.stop_sites()
    assert not (config.bench_root() / ".open_9999.pid").exists() and "no bench open" in capsys.readouterr().out


def test_the_table_shows_a_models_best_row_and_its_training_policy_row():
    rows = {"ade": [
        {"model_id": "m", "policy": "C2F", "head": "canvas probe", "value": 30.0},
        {"model_id": "m", "policy": "R-IID", "head": "canvas probe", "value": 27.0},
        {"model_id": "m", "policy": "R-IID", "head": "teacher head", "value": 11.0},
    ], "davis": [
        {"model_id": "m", "policy": "R-IID", "head": "DINOv3", "value": 39.0},
        {"model_id": "m", "policy": "R-IID", "head": "own", "value": 41.0, "own_setting": True},
    ]}
    site.mark_roles(rows, [{"model_id": "m", "train_policy_names": ["R-IID"]}], {"tasks": {"ade": {"higher_better": True}, "davis": {"higher_better": True}}})
    assert [r["roles"] for r in rows["ade"]] == [["best"], ["trained"], []]
    assert [r["roles"] for r in rows["davis"]] == [["best", "trained"], []]       # the model's own propagation setting is never picked


def test_a_teacher_head_on_a_models_output_is_never_a_score(tmp_path, monkeypatch):
    monkeypatch.setenv("BENCH_ROOT", str(tmp_path))
    """Every score comes from a head trained on the model's own output: the teacher's head reading it lies outside the protocol, so
    the tables and the viewer never show it."""
    nyu = {"scene": "centre square", "teacher_input": "the frame's centre square, bilinear to 512 px", "head": "teacher head"}
    assert viewer_data.off_protocol("nyu", tmp_path, nyu) == "teacher head"
    ssv2 = {"scene": "centre square", "model_scene": "original to scene", "probe_view": "square", "head": "teacher attentive probe"}
    assert viewer_data.off_protocol("ssv2", tmp_path, ssv2) == "teacher head"


def test_a_row_measured_on_another_scene_than_its_task_says_so():
    """Older results carry no scene and were measured on the squashed scene."""
    note = "measured on the 512² squash (the protocol: centre square)"
    assert note in site.conditions({}, {"has_weights": True}, "nyu")
    assert note not in site.conditions({"scene": "centre square"}, {"has_weights": True}, "nyu")
    assert site.conditions({}, {"has_weights": True}, "ade") == "none"
    assert "measured on" not in site.conditions({"scene": "centre square"}, {"has_weights": True}, "ade_square")


def test_an_ssv2_probe_trained_on_stretched_crops_is_flagged(tmp_path, monkeypatch):
    monkeypatch.setenv("BENCH_ROOT", str(tmp_path))
    """Probes of an earlier version took 3:4-4:3 crops resized to a square; the new ones record their square crop."""
    (tmp_path / "attentive_probe_own.json").write_text(json.dumps({"epochs": 20}))
    current = {"scene": "centre square", "model_scene": "original to scene", "probe_view": "square"}
    model, canvas = {**current, "head": "model attentive probe"}, {**current, "head": "canvas probe"}
    assert viewer_data.off_protocol("ssv2", tmp_path, model) == "stretched crops"
    (tmp_path / "attentive_probe_own.json").write_text(json.dumps({"epochs": 20, "train_crop": "square, 40-100% of the largest square"}))
    assert viewer_data.off_protocol("ssv2", tmp_path, model) == "head input" and viewer_data.off_protocol("ssv2", tmp_path, canvas) == "no head record"
    nyu = {"scene": "centre square", "teacher_input": "the frame's centre square, bilinear to 512 px"}
    assert viewer_data.off_protocol("nyu", tmp_path, nyu) is None and viewer_data.off_protocol("nyu", tmp_path, {}) == "scene"
    assert viewer_data.off_protocol("nyu", tmp_path, {"scene": "centre square"}) == "teacher input"      # the teacher read the model's scene


def test_measured_baseline_rows_take_their_value_from_results(root):
    """A reference model's result and the teacher on the same samples fill baseline rows; an unfinished run, or one under a superseded
    protocol (here the tracking rule before the grid's), leaves its row out, as it would keep a model's row out of the headline."""
    current = {"value": 48.0, "n_items": 30, "n_expected": 30, "scene": "centre square", "objects_rule": "given at the first frame it occupies a cell of the 32 x 32 grid"}
    for name, result in (("C2F_K4_v0_reset", current), ("C2F_K1_v0_reset", {**current, "objects_rule": "given at first visible frame"})):
        (root / "results" / "canvit_b_released" / "davis" / name).mkdir(parents=True)
        (root / "results" / "canvit_b_released" / "davis" / name / "result.json").write_text(json.dumps(result))
    rows = [{"label": "CanViT", "kind": "measured", "from_result": {"model_id": "canvit_b_released", "folder": "C2F_K4_v0_reset"}},
            {"label": "not run", "kind": "measured", "from_result": {"model_id": "canvit_b_released", "folder": "C2F_K2_v0_reset"}},
            {"label": "old rule", "kind": "measured", "from_result": {"model_id": "canvit_b_released", "folder": "C2F_K1_v0_reset"}},
            {"label": "teacher", "kind": "measured", "from_teacher": {"own_setting": False}}]
    models = [{"teacher_same_samples": 67.9, "n_items": 30, "n_expected": 30, "own_setting": False, "off_protocol": False},
              {"teacher_same_samples": 62.7, "n_items": 30, "n_expected": 30, "own_setting": False, "off_protocol": True}]
    found = site.measured_rows("davis", rows, models)
    assert [(r["label"], r["value"]) for r in found] == [("CanViT", 48.0), ("teacher", 67.9)]
    assert all("from_result" not in r and "from_teacher" not in r for r in found)


def test_flops_series_join_a_models_k_and_cost_baselines(tmp_path, monkeypatch):
    monkeypatch.setenv("BENCH_ROOT", str(tmp_path))
    costs = {"glimpse_models": {"m": {"per_look": 10.0, "read": 1.0}, "c": {"per_look": 5.0, "read": 0.5}}, "one_pass": {"DINOv3-B 512x512": 215.0}}
    rows = [{"model_id": "m", "label": "M", "policy": "R-IID", "state": "reset", "head": "lp", "budget": f"K={k}", "value": v, "roles": ["best"] if k == 4 else []}
            for k, v in ((1, 30.0), (4, 40.0), (2, 35.0))]
    task = {"rows": [{"label": "T", "kind": "measured", "value": 67.9, "flops": {"one_pass": "DINOv3-B 512x512"}},
                     {"label": "P", "kind": "paper", "value": 72.3, "flops": {"gflops": 26, "note": "MACs x2"}},
                     {"label": "C4", "kind": "measured", "value": 57.0, "flops": {"glimpse_model": "c", "looks": 4, "series": "CanViT"}},
                     {"label": "C1", "kind": "measured", "value": 51.0, "flops": {"glimpse_model": "c", "looks": 1, "series": "CanViT"}},
                     {"label": "none", "kind": "paper", "value": 80.0}]}
    found = {s["name"]: s for s in site.flops_series("davis", task, rows, costs, None)}
    assert [p[:2] for p in found["M, R-IID reset"]["points"]] == [[11.0, 30.0], [21.0, 35.0], [41.0, 40.0]]
    assert found["T"]["points"][0][:2] == [215.0, 67.9] and found["P"]["points"][0][0] == 26
    assert [p[0] for p in found["CanViT"]["points"]] == [5.5, 20.5] and found["CanViT"]["group"] == "reference" and "none" not in found
    still = [{"model_id": "m", "label": "M", "policy": "C2F", "head": "probe", "value": 27.0, "roles": ["best"], "curve": [[1, 20.0], [21, 27.0]]}]
    assert site.flops_series("ade", {"rows": []}, still, costs, None)[0]["points"] == [[11.0, 20.0, "glimpse 1"], [211.0, 27.0, "glimpse 21"]]


def test_a_guided_policy_without_its_own_k1_takes_the_base_policys(tmp_path, monkeypatch):
    """EG-C2F's first look of a frame is C2F's whole scene, so where only C2F K=1 was run a copy of that row under EG-C2F gives the table's
    options and the graphs' series their K=1, marked as C2F's measurement and never a pick; a guided K=1 of its own is kept, a setting the
    guided policy has no rows in gets no copy, and other policies' rows are never mixed in."""
    monkeypatch.setenv("BENCH_ROOT", str(tmp_path))
    costs = {"glimpse_models": {"c": {"per_look": 15.0, "read": 2.0}}, "one_pass": {}}
    row = lambda policy, k, v, state="reset", **more: {"model_id": "c", "label": "C", "policy": policy, "state": state, "head": "lp", "budget": f"K={k}", "value": v,
                                                       "cosine": v / 100, "conditions": "30 of 30 videos", "roles": [], "headline": True, **more}
    rows = [row("EG-C2F", 2, 52.0), row("EG-C2F", 4, 55.0, roles=["best"]), row("C2F", 1, 49.0, budget_points=[[17.0, 49.0, "K=1"]]), row("C2F", 4, 54.0),
            row("R-IID", 1, 40.0), row("C2F", 1, 20.0, state="keep")]
    copies = site.first_look_rows(rows)
    assert len(copies) == 1 and copies[0]["value"] == 49.0 and copies[0]["state"] == "reset"      # keep has no EG-C2F rows: no copy
    assert (copies[0]["policy"], copies[0]["same_look_as"], copies[0]["roles"], copies[0]["headline"]) == ("EG-C2F", "C2F K=1", [], False)
    assert "budget_points" not in copies[0] and copies[0]["conditions"].startswith("30 of 30 videos; the C2F K=1 measurement")
    found = {s["name"]: s for s in site.flops_series("davis", {"rows": []}, rows + copies, costs, None)}
    assert found["C, EG-C2F reset"]["points"] == [[17.0, 49.0, "K=1, the same look as C2F K=1"], [32.0, 52.0, "K=2"], [62.0, 55.0, "K=4"]]
    assert [p[1] for p in site.cosine_series("davis", rows + copies, costs)[0]["points"]] == [0.49, 0.52, 0.55]
    assert site.first_look_rows([row("EG-C2F", 1, 50.0), *rows]) == []


def test_a_multi_box_policy_takes_obj_mf_k1_of_its_case_where_every_frame_has_a_box(tmp_path, monkeypatch):
    """Obj-MFS-Overlap and Obj-Overlap place one fixation on a box centre at K=1, as Obj-MF-Overlap of the same case does, so their K=1 is Obj-MF-Overlap's row,
    charged at Obj-MF-Overlap's look; not on a set with frames without a box (there each policy draws its own U-IID places), and never across
    cases (Obj-Tile takes Obj-MF-Tile's, not Obj-MF-Overlap's)."""
    monkeypatch.setenv("BENCH_ROOT", str(tmp_path))
    entries = {"Obj-MF-Tile": {"per_look": 26.8, "read": 8.0, "by_count": {"1": 26.8, "2": 17.0, "4": 11.0}},
               "Obj-Tile": {"per_look": 26.5, "read": 8.0, "by_count": {"1": 26.5, "2": 16.8, "4": 10.9}}}
    monkeypatch.setattr(site, "look_entry", lambda costs, model, policy=None, task=None: entries.get(policy, entries["Obj-MF-Tile"]))
    monkeypatch.setattr(site, "boxes_on_every_frame", lambda key: key == "davis")
    row = lambda policy, k, v, **more: {"model_id": "m", "label": "M", "policy": policy, "state": "reset", "head": "lp", "budget": f"K={k}", "value": v,
                                        "conditions": "30 of 30 videos", "roles": [], "headline": True, **more}
    rows = [row("Obj-Tile", 2, 53.5), row("Obj-Tile", 4, 55.1, roles=["best"]), row("Obj-MF-Tile", 1, 51.7), row("Obj-MF-Overlap", 1, 50.2)]
    copies = site.first_look_rows(rows, "davis")
    assert [(c["policy"], c["same_look_as"], c["value"], c["roles"]) for c in copies] == [("Obj-Tile", "Obj-MF-Tile K=1", 51.7, [])]
    assert "one fixation on a box centre" in copies[0]["conditions"]
    assert site.first_look_rows(rows, "mose") == [] and site.first_look_rows(rows) == []
    found = {s["name"]: s for s in site.flops_series("davis", {"rows": []}, rows + copies, {"glimpse_models": {}, "one_pass": {}}, None)}
    assert found["M, Obj-Tile reset"]["points"] == [[26.8 + 8.0, 51.7, "K=1, the same look as Obj-MF-Tile K=1"],
                                                       [2 * 16.8 + 8.0, 53.5, "K=2"], [4 * 10.9 + 8.0, 55.1, "K=4"]]


def test_boxes_on_every_frame_reads_the_tracker_boxes(monkeypatch):
    full = {"videos": {"a": {"frames": 2, "boxes": {"1": [[0, 0, 1, 1], None], "2": [None, [0, 0, 1, 1]]}}}}
    gap = {"videos": {"a": {"frames": 2, "boxes": {"1": [[0, 0, 1, 1], None]}}}}
    monkeypatch.setattr(site.information, "tracker_boxes", lambda key: {"full": full, "gap": gap}.get(key))
    assert site.boxes_on_every_frame("full") and not site.boxes_on_every_frame("gap") and not site.boxes_on_every_frame("none")


def test_the_overview_budget_reads_each_headline_row_at_what_it_costs(tmp_path, monkeypatch):
    """The overview's compute budget (bench.js) picks among the rows a model's best score is picked from ("headline"), each with its
    readings' costs, cheapest first: a video row after its K looks, a still row after every glimpse of its curve."""
    monkeypatch.setenv("BENCH_ROOT", str(tmp_path))
    costs = {"glimpse_models": {"m": {"per_look": 10.0, "read": 1.0}}, "one_pass": {}}
    video = {"model_id": "m", "policy": "R-IID", "state": "reset", "budget": "K=4", "value": 40.0}
    still = {"model_id": "m", "policy": "C2F", "budget": "21", "value": 27.0, "curve": [[21, 27.0], [1, 20.0]]}
    assert site.budget_points("davis", video, costs) == [[41.0, 40.0, "K=4"]]
    assert site.budget_points("ssv2", video, costs) == [[656.0, 40.0, "K=4"]]      # an SSv2 output is a video of 16 frames
    assert site.budget_points("ade", still, costs) == [[11.0, 20.0, "glimpse 1"], [211.0, 27.0, "glimpse 21"]]
    assert site.budget_points("ade", {**still, "model_id": "unmeasured"}, costs) is None
    rows = {"ade": [{"model_id": "m", "value": 30.0}, {"model_id": "m", "value": 31.0, "partial": True}, {"model_id": "m", "value": 29.0, "own_setting": True}]}
    site.mark_roles(rows, [{"model_id": "m"}], {"tasks": {"ade": {"higher_better": True}}})
    assert [r["headline"] for r in rows["ade"]] == [True, False, False]


def test_models_sit_at_their_resolution_and_series_and_pairs_name_their_models(tmp_path, monkeypatch):
    """The Resolution toggle (bench.js) shows the 720 px models (run on 720 px scenes, at720 or native) apart from the rest."""
    assert [site.resolution_of({"scene_px": px}) for px in (512, 720, 1280, None)] == [512, 720, 512, 512]
    monkeypatch.setenv("BENCH_ROOT", str(tmp_path))
    costs = {"glimpse_models": {"m": {"per_look": 10.0, "read": 1.0}}, "one_pass": {}}
    rows = [{"model_id": "m", "label": "M", "policy": "R-IID", "state": "reset", "head": "lp", "budget": "K=1", "value": 30.0, "roles": ["best"]}]
    assert site.flops_series("davis", {"rows": []}, rows, costs, None)[0]["model_id"] == "m"
    videos = {f"v{i}": (50.0 + i, 1) for i in range(12)}
    pair = [dict(rows[0], model_id=m, label=m, per_video=videos, n_items=12, n_expected=12) for m in ("a", "b")]
    assert site.same_condition_pairs(pair)[0]["models"] == ["a", "b"]


def test_a_models_flops_come_from_its_measurement_then_its_declaration(root):
    folder = root / "models" / MODEL
    rec = json.loads((folder / "model.json").read_text())
    (folder / "model.json").write_text(json.dumps({**rec, "gflops_per_look": 12.0, "gflops_per_read": 2.0}))
    assert record.flops_of(MODEL) == {"per_look": 12.0, "read": 2.0, "source": "declared"}
    measured = root / "results" / MODEL / "flops"
    measured.mkdir(parents=True)
    (measured / "flops.json").write_text(json.dumps({"per_look": 35.1, "read": 1.6}))
    assert record.flops_of(MODEL) == {"per_look": 35.1, "read": 1.6, "source": "measured"}


def test_a_row_is_charged_at_its_own_policys_look_cost(root):
    """flops.json and latency.json measured per look policy: each row's series takes its policy's look; a policy not measured, or a file
    without policies, takes the top-level value."""
    measured = root / "results" / MODEL / "flops"
    measured.mkdir(parents=True)
    (measured / "flops.json").write_text(json.dumps({"per_look": 30.0, "read": 2.0, "policies": {"R-IID": {"per_look": 30.0, "read": 2.0}, "U-IID": {"per_look": 20.0, "read": 2.0}}}))
    assert record.flops_of(MODEL, "U-IID") == {"per_look": 20.0, "read": 2.0, "source": "measured"}
    assert record.flops_of(MODEL, "C2F")["per_look"] == 30.0 and record.flops_of(MODEL)["per_look"] == 30.0
    costs = {"glimpse_models": {}, "one_pass": {}}
    rows = [{"model_id": MODEL, "label": "m", "policy": p, "state": "reset", "head": "own", "budget": "K=4", "value": v, "roles": ["best"]} for p, v in (("R-IID", 40.0), ("U-IID", 45.0))]
    found = {s["name"]: s["points"][0][0] for s in site.flops_series("davis", {"rows": []}, rows, costs, None)}
    assert found == {"m, R-IID reset": 122.0, "m, U-IID reset": 82.0}
    timed = root / "results" / MODEL / "latency"
    timed.mkdir(parents=True)
    (timed / "latency.json").write_text(json.dumps({"per_look_ms": 3.0, "read_ms": 0.5, "device": "GPU", "policies": {"U-IID": {"per_look_ms": 2.0, "read_ms": 0.5}}}))
    table = site.latency_table("rtx5090")
    assert site.latency_cost(table, MODEL, 4, "U-IID") == pytest.approx(8.5) and site.latency_cost(table, MODEL, 4, "R-IID") == pytest.approx(12.5)
    key = record.all_records()[0]["model_key"]      # the viewer's settings write the policy with an underscore
    assert view.look_costs(key, "U_IID_K4_v0_reset") == (20.0, 2.0) and view.look_costs(key, "R_IID_K1_v0_keep") == (30.0, 2.0)
    assert view.look_costs(key, "C2F_v0") == (30.0, 2.0) and view.look_costs(key) == (30.0, 2.0)


def _grid_names(blueprint):
    """The view names of a layout's grid rows, without the charts row; a cell holding two views (A and B) is a list."""
    names = []
    for row in blueprint.root_container.contents[:-1]:
        names.append([[v.name for v in cell.contents] if not hasattr(cell, "origin") else cell.name for cell in row.contents])
    return names


def test_layouts_put_sources_in_rows_and_steps_in_columns():
    """Tracking 3 x 5; ADE and NYU 3 x 4 with the cosine on top of the feature column; ImageNet 2 x 3 with the cosine
    bottom left."""
    one, two = [("k", "s", "x")], [("k", "s", "A x"), ("k2", "s2", "B y")]
    tracking = _grid_names(view.tracking_layout(one))
    assert [len(r) for r in tracking] == [5, 5, 5] and tracking[0][2] == "4 truth" and tracking[2][0] == "2 model looks" and tracking[2][4] == "5 model F: boundary"
    assert [len(r) for r in _grid_names(view.tracking_layout(two))] == [5, 5, 5, 5]
    for layout, task in ((view.segmentation_layout, "segmentation"), (view.depth_layout, "depth")):
        grid = _grid_names(layout(one))
        assert [len(r) for r in grid] == [4, 4, 4]
        assert [r[1] for r in grid] == ["3 model cosine to the teacher", "3 teacher output", "3 model output"]
        assert grid[2][2] == f"4 model {task}"
        assert _grid_names(layout(two))[0][1] == ["3 A cosine to the teacher", "3 B cosine to the teacher"]
    grid = _grid_names(view.classification_layout(one))
    assert grid == [["1 photo", "2 teacher input: whole scene", "2 model looks"], ["3 model cosine to the teacher", "3 teacher output", "3 model output"]]


def test_every_task_has_one_table_per_view_and_marked_rows_sit_in_their_view():
    """One toggle between our preferable (centre square) and their preferable (whole image). A method that crops inside
    the centre square by its own choice, and the squashed DINOv3-B rows (CanViT's way), belong to their preferable."""
    base = site.baselines()
    seen = {}
    for key in base["order"]:
        task = base["tasks"][key]
        assert task["view"] in base["views"], key
        assert (task["family"], task["view"]) not in seen, key
        seen[(task["family"], task["view"])] = key
        for row in task["rows"]:
            if row.get("squashed") or row.get("crop_subset"):
                assert task["view"] == "their", (key, row["label"])
    assert {family for family, _ in seen} == {"davis", "ytvos", "mose", "ssv2", "ade", "imagenet", "nyu", "tapvid", "navi", "spair"}
    assert all(viewer_data.TASKS[key]["family"] == base["tasks"][key]["family"] and viewer_data.TASKS[key]["view"] == base["tasks"][key]["view"] for key in viewer_data.TASKS)


def test_only_full_current_protocol_rows_become_headlines():
    """Rows of a superseded protocol, partial samples or a short-trained head never become a headline score."""
    base = {"tasks": {"nyu": {"higher_better": False}}}
    rows = lambda **extra: {"model_id": "m", "policy": "C2F", "head": "per-model head", "value": 0.5, **extra}
    found = {"nyu": [rows(value=0.30, off_protocol=True), rows(value=0.35, partial=True), rows(value=0.40, short_head=True), rows(value=0.6)]}
    site.mark_roles(found, [{"model_id": "m", "train_policy_names": ["U-IID"]}], base)
    assert [r["value"] for r in found["nyu"] if "best" in r["roles"]] == [0.6]
    held = {"nyu": [rows(value=0.30, off_protocol=True), rows(value=0.35, partial=True)]}
    site.mark_roles(held, [{"model_id": "m"}], base)
    assert [r["roles"] for r in held["nyu"]] == [["held_back"], []]


def test_shared_frames_come_from_a_folder_of_the_current_protocol(root):
    """A model still holding a superseded scene must not lend its frames to the current pages (NYU)."""
    old, new = root / "results" / "old" / "nyu", root / "results" / "new" / "nyu"
    for folder, scene in ((old, None), (new, "centre square")):
        (folder / "shared").mkdir(parents=True)
        (folder / "shared" / "room.npz").write_bytes(b"x")
        (folder / "C2F_v0").mkdir()
        (folder / "C2F_v0" / "result.json").write_text(json.dumps({"task": "nyu", "scene": scene, "head": "per-model head", "value": 0.5}))
    for model_id in ("old", "new"):
        (root / "models" / model_id).mkdir(parents=True)
        (root / "models" / model_id / "model.json").write_text(json.dumps({**RECORD, "model_id": model_id, "model_key": model_id}))
    assert viewer_data.shared_file("nyu", "room") == new / "shared" / "room.npz"


def test_a_head_trained_on_other_episodes_than_the_model_is_off_protocol(root):
    """The standard head trains and is selected on the model's own training looks, as many glimpses as its longest training episode, the
    loss after every glimpse (policies.head_episode, from the record's train_episode); a head on any other episodes, or of a model that
    declares none, is a superseded result."""
    episode = {"kind": "glances", "warmup_max": 8, "graded": 8, "stay": 0.3, "policy": "U-IID"}
    standard = {"kind": "longest", "train": episode, "source": "canvas", "layer_norm": True}
    (root / "models" / "u").mkdir(parents=True)
    (root / "models" / "u" / "model.json").write_text(json.dumps({**RECORD, "model_id": "u", "model_key": "u", "train_policy_names": ["U-IID"], "train_episode": episode, "has_canvas": True}))
    task = root / "results" / "u" / "ade_square"
    task.mkdir(parents=True)
    result = {"scene": "centre square", "head": "canvas probe"}
    (task / "canvas_probe.json").write_text(json.dumps({"steps": 40000, "train_looks": "U-IID", "glimpses": 21, "train_scene": "original to scene"}))
    assert viewer_data.off_protocol("ade_square", task, result) == "head episode"     # 21 U-IID glimpses: not the standard
    (task / "canvas_probe.json").write_text(json.dumps({"steps": 40000, "episode": episode, "train_scene": "original to scene"}))
    assert viewer_data.off_protocol("ade_square", task, result) == "head episode"     # the training draws themselves: not the longest
    (task / "canvas_probe.json").write_text(json.dumps({"steps": 40000, "episode": standard}))
    assert viewer_data.off_protocol("ade_square", task, result) == "head input"       # crops resized once from the original
    (task / "canvas_probe.json").write_text(json.dumps({"steps": 40000, "episode": standard, "train_scene": "original to scene"}))
    assert viewer_data.off_protocol("ade_square", task, result) is None
    assert viewer_data.off_protocol("ade_square", task, {**result, "head": "DINOv3 probe"}) is None


def test_results_from_superseded_protocols_are_named(root):
    """Tracking before objects entering later were given, SSv2 frames enlarged from 256² or read by the other view's
    probe, and heads trained on enlarged 512 px crops all lie outside the current protocol; a 512 px bilinear model's old heads stand."""
    old = {"scene": "centre square", "videos": {"v": {"objects": {"1": {"j": 0.5, "f": 0.5}}}}}
    pixel = {**old, "objects_rule": "given at first visible frame"}      # the rule before the grid's
    new = {**old, "objects_rule": "given at the first frame it occupies a cell of the 32 x 32 grid"}
    assert viewer_data.off_protocol("davis", root, old) == viewer_data.off_protocol("davis", root, pixel) == "tracking rule"
    assert viewer_data.off_protocol("davis", root, new) is None
    assert viewer_data.off_protocol("mose_whole", root, {**pixel, "scene": "512 squash"}) == "tracking rule"
    ssv2 = {"scene": "512 squash", "head": "teacher attentive probe", "model_scene": "original to scene", "probe_view": "square"}
    assert viewer_data.off_protocol("ssv2_whole", root, ssv2) == "probe view"
    assert viewer_data.off_protocol("ssv2_whole", root, {**ssv2, "model_scene": None}) == "model scene"
    for model_id, scene_px, scene_filter, expected in (("bilinear512", 512, "PIL.BILINEAR", "head episode"), ("box1280", 1280, "PIL.BOX", "head episode")):
        (root / "models" / model_id).mkdir(parents=True)
        (root / "models" / model_id / "model.json").write_text(json.dumps({**RECORD, "model_id": model_id, "model_key": model_id, "scene_px": scene_px, "scene_filter": scene_filter}))
        task = root / "results" / model_id / "nyu"
        task.mkdir(parents=True)
        result = {"scene": "centre square", "teacher_input": "the frame's centre square, bilinear to 512 px", "head": "per-model head"}
        assert viewer_data.off_protocol("nyu", task, result) == "no head record"
        (task / "depth_heads.json").write_text(json.dumps({"steps": 38400}))
        assert viewer_data.off_protocol("nyu", task, result) == expected


def test_a_blocking_check_keeps_a_row_out_of_the_headline():
    assert site.headline_ready({"check_failures": {"reset_alignment": (3, 690)}})
    assert not site.headline_ready({"check_failures": {"first_frames_equal": (1, 690)}})


def test_the_cosine_and_latency_graphs_follow_the_shown_rows(root, monkeypatch):
    """The cosine graph joins the shown rows' cosine along their GFLOPs, for models only; the latency graph puts the same rows and the
    timed baselines on this machine's milliseconds, and leaves out what was not timed. Both name a series as the GFLOPs graph does."""
    monkeypatch.setattr(site.record, "flops_of", lambda model, policy=None, task=None: {"per_look": 10.0, "read": 2.0} if model == MODEL else None)
    costs = {"glimpse_models": {}, "one_pass": {"DINOv3-B 512x512": 215.0}}
    rows = [{"model_id": MODEL, "label": "m", "policy": "R-IID", "state": "reset", "head": "own", "budget": f"K={k}", "value": 40.0 + k, "roles": ["best"] if k == 4 else [],
             "cosine": 0.5 + k / 100} for k in (1, 4)]
    cosine = site.cosine_series("davis", rows, costs)
    assert cosine == [{"name": "m, R-IID reset", "group": "model", "model_id": MODEL, "points": [[12.0, 0.51, "K=1"], [42.0, 0.54, "K=4"]]}]
    still = [{"model_id": MODEL, "label": "m", "policy": "C2F", "state": None, "head": "probe", "budget": "21", "value": 45.0, "roles": ["best"], "curve": [[1, 30.0], [2, 35.0]],
              "cosine_curve": [[1, 0.4], [2, 0.6]]}]
    assert site.cosine_series("ade_square", still, costs)[0]["points"] == [[12.0, 0.4, "glimpse 1"], [22.0, 0.6, "glimpse 2"]]
    timing = {"glimpse_models": {MODEL: {"per_look": 4.0, "read": 0.5}}, "one_pass": {"DINOv3-B 512x512": 3.0}}
    task = {"rows": still + [{"label": "DINOv3-B", "kind": "measured", "value": 48.0, "flops": {"one_pass": "DINOv3-B 512x512"}},
                             {"label": "paper method", "kind": "paper", "value": 30.0, "flops": {"gflops": 50.0}}]}
    series = site.flops_series("ade_square", task, still, costs, None, cost=lambda model, looks, policy=None: site.latency_cost(timing, model, looks, policy), one_pass=timing["one_pass"], tag_rows=False)
    assert [(s["name"], s["points"][0][0]) for s in series] == [("m, C2F probe", 4.5), ("DINOv3-B", 3.0)]      # the paper's GFLOPs say nothing of time


def test_a_model_without_gpu_time_stays_out_of_the_latency_graph(root):
    """Latency is GPU time (CUDA graph replay); a model whose run() could not be captured has only its eager time, which is not on the
    same footing, so the latency table leaves it out."""
    results = config.results_dir()
    for name, found in {"timed": {"per_look_ms": 2.0, "read_ms": 0.1, "device": "GPU", "wall_clock": {"per_look_ms": 4.0, "read_ms": 0.2}},
                        "not_captured": {"wall_clock": {"per_look_ms": 4.0, "read_ms": 0.2}, "capture_error": "AcceleratorError: operation not permitted when stream is capturing"}}.items():
        (results / name / "latency").mkdir(parents=True)
        (results / name / "latency" / "latency.json").write_text(json.dumps(found))
    table = site.latency_table("rtx5090")
    assert table["glimpse_models"] == {"timed": {"per_look": 2.0, "read": 0.1, "device": "GPU", "policies": {}}}
    assert site.latency_cost(table, "timed", 4) == pytest.approx(8.1) and site.latency_cost(table, "not_captured", 4) is None


GPU_NAME, NANO_NAME = "NVIDIA GeForce RTX 5090", "Orin Nano"


def write_latency(results, files: dict[str, dict[str, dict]], baselines: dict[str, dict]) -> None:
    """{model: {file name: content}} under results/<model>/latency/, and {file name: content} of the baselines' files."""
    for model, found in files.items():
        (results / model / "latency").mkdir(parents=True, exist_ok=True)
        for name, content in found.items():
            (results / model / "latency" / name).write_text(json.dumps(content))
    for name, content in baselines.items():
        (results / name).write_text(json.dumps(content))


LATENCY_FILES = {
    MODEL: {"latency.json": {"per_look_ms": 3.0, "read_ms": 0.5, "device": GPU_NAME, "policies": {"R-IID": {"per_look_ms": 2.5, "read_ms": 0.5}}},
            "latency_still.json": {"per_look_ms": 2.0, "read_ms": 0.5, "passes": 1, "device": GPU_NAME},
            "latency_nano.json": {"per_look_ms": 30.0, "read_ms": 4.0, "device": NANO_NAME, "policies": {"R-IID": {"per_look_ms": 31.0, "read_ms": 4.0}}},
            "latency_nano_still.json": {"per_look_ms": 20.0, "read_ms": 4.0, "passes": 1, "device": NANO_NAME}},
    # timed on the RTX 5090 alone; its still file holds no time (its run() at still_passes could not be captured)
    "gpu_only": {"latency.json": {"per_look_ms": 1.0, "read_ms": 0.1, "device": GPU_NAME},
                 "latency_still.json": {"wall_clock": {"per_look_ms": 2.0, "read_ms": 0.2}, "passes": 1, "capture_error": "AcceleratorError"}},
    "nano_only": {"latency_nano.json": {"per_look_ms": 10.0, "read_ms": 1.0, "device": NANO_NAME}},      # no still file: its own file on still images
}
LATENCY_BASELINES = {"latency_baselines.json": {"one_pass": {"DINOv3-B 512x512": 3.3, "DINOv3-B 256x256": 1.8}, "device": GPU_NAME, "method": "CUDA graph replay"},
                     "latency_baselines_nano.json": {"one_pass": {"DINOv3-B 512x512": 60.0, "DINOv3-B 960x1712": None}, "device": NANO_NAME, "method": "trtexec"}}


def test_each_device_reads_its_own_latency_files_and_still_tasks_take_the_still_file(root):
    """The Latency toggle's devices (site.LATENCY_DEVICES, the Jetson Nano first) read their own files of one schema. On a still-image task a
    model with a still file is charged it, as FLOPs are (record.flops_of), and nothing where it holds no time; a model or baseline size a
    device has no value for is not in that device's table. A device without files still has its choice, with no device name."""
    assert [d["id"] for d in site.LATENCY_DEVICES] == ["nano", "rtx5090"]
    results = config.results_dir()
    write_latency(results, {MODEL: {"latency.json": LATENCY_FILES[MODEL]["latency.json"]}}, {})
    alone = {d["id"]: site.latency_table(d["id"]) for d in site.LATENCY_DEVICES}
    assert alone["nano"] == {"glimpse_models": {}, "still_models": {}, "one_pass": {}, "devices": []}
    assert site.latency_devices(alone) == [{"id": "nano", "label": "Jetson Nano", "device": None, "method": "ms on Jetson Nano (TensorRT, FP32), batch 1, CUDA graph"},
                                           {"id": "rtx5090", "label": "RTX 5090", "device": GPU_NAME, "method": f"GPU ms on {GPU_NAME}, batch 1, CUDA graph"}]
    write_latency(results, LATENCY_FILES, LATENCY_BASELINES)
    nano, gpu = site.latency_table("nano"), site.latency_table("rtx5090")
    assert set(nano["glimpse_models"]) == {MODEL, "nano_only"} and set(gpu["glimpse_models"]) == {MODEL, "gpu_only"}
    assert nano["one_pass"] == {"DINOv3-B 512x512": 60.0} and gpu["one_pass"] == {"DINOv3-B 512x512": 3.3, "DINOv3-B 256x256": 1.8}
    assert nano["devices"] == [NANO_NAME] and gpu["devices"] == [GPU_NAME]
    assert set(nano["still_models"]) == {MODEL} and gpu["still_models"]["gpu_only"] is None
    cost = site.latency_cost
    assert cost(nano, MODEL, 4, "R-IID", "davis") == pytest.approx(128.0) and cost(gpu, MODEL, 4, "R-IID", "davis") == pytest.approx(10.5)
    assert cost(nano, MODEL, 4, "R-IID", "nyu") == pytest.approx(84.0) and cost(gpu, MODEL, 4, "C2F", "ade_square") == pytest.approx(8.5)
    assert cost(gpu, MODEL, 4, "C2F", "davis") == pytest.approx(12.5) and cost(gpu, MODEL, 4) == pytest.approx(12.5)
    assert cost(gpu, "gpu_only", 4, None, "davis") == pytest.approx(4.1) and cost(gpu, "gpu_only", 4, None, "imagenet") is None
    assert cost(nano, "nano_only", 4, None, "nyu") == pytest.approx(41.0) and cost(nano, "gpu_only", 4, None, "davis") is None


def test_the_index_holds_a_latency_series_per_device(root, monkeypatch):
    """task["latency_series"] is {device: series} for every device of the toggle, and index["latency_devices"] lists them in display order
    with the device names their files give and how they were timed. A still-image task takes the still files."""
    write_latency(config.results_dir(), LATENCY_FILES, LATENCY_BASELINES)
    row = lambda **fields: {"label": "m", "model_id": MODEL, "step": 1, "kind": "model", "state": None, "head": "own", "n_items": 30, "n_expected": 30, "own_setting": False,
                                  "check_failures": {}, "conditions": "none", "teacher": "dinov3_vitb16", **fields}
    rows = {"davis": [row(policy="R-IID", budget=f"K={k}", state="keep", value=40.0 + k) for k in (1, 4)],
            "nyu": [row(policy="C2F", budget="21", value=0.4, curve=[[1, 0.6], [2, 0.5]])]}
    monkeypatch.setattr(site, "model_rows", lambda records: {key: [dict(r) for r in found] for key, found in rows.items()})
    monkeypatch.setattr(site, "information_series", lambda *args, **kwargs: [])
    index = site.build()
    assert index["latency_devices"] == [{"id": "nano", "label": "Jetson Nano", "device": NANO_NAME, "method": "ms on Jetson Nano (TensorRT, FP32), batch 1, CUDA graph"},
                                        {"id": "rtx5090", "label": "RTX 5090", "device": GPU_NAME, "method": f"GPU ms on {GPU_NAME}, batch 1, CUDA graph"}]
    assert "latency_device" not in index
    assert all(set(task["latency_series"]) == {"nano", "rtx5090"} for task in index["tasks"].values())
    points = lambda key, device: {s["name"]: [p[0] for p in s["points"]] for s in index["tasks"][key]["latency_series"][device]}
    assert points("davis", "nano")["m, R-IID keep"] == pytest.approx([35.0, 128.0]) and points("davis", "rtx5090")["m, R-IID keep"] == pytest.approx([3.0, 10.5])
    assert points("nyu", "nano")["m, C2F own"] == pytest.approx([24.0, 44.0]) and points("nyu", "rtx5090")["m, C2F own"] == pytest.approx([2.5, 4.5])
    ade = {device: points("ade_square", device) for device in ("nano", "rtx5090")}      # a DINOv3-B size the Nano has no value for is not in its graph
    assert ade["nano"] == {"DINOv3-B, 512 px, centre square": [60.0]}
    assert ade["rtx5090"] == {"DINOv3-B, 512 px, centre square": [3.3], "DINOv3-B, 256 px, centre square": [1.8]}
    assert json.loads((config.site_dir() / "index.json").read_text())["latency_devices"] == index["latency_devices"]


def test_a_model_with_still_passes_is_charged_their_flops_on_still_images(tmp_path, monkeypatch):
    monkeypatch.setenv("BENCH_ROOT", str(tmp_path))
    folder = tmp_path / "results" / MODEL / "flops"
    folder.mkdir(parents=True)
    (folder / "flops.json").write_text(json.dumps({"per_look": 24.0, "read": 1.6}))
    assert record.flops_of(MODEL, task="nyu")["per_look"] == 24.0       # no still measurement: the folder's own
    (folder / "flops_still.json").write_text(json.dumps({"per_look": 17.3, "read": 1.6, "passes": 1}))
    assert record.flops_of(MODEL, task="nyu")["per_look"] == 17.3 and record.flops_of(MODEL, task="ade_square")["per_look"] == 17.3
    assert record.flops_of(MODEL, task="davis")["per_look"] == 24.0 and record.flops_of(MODEL)["per_look"] == 24.0
