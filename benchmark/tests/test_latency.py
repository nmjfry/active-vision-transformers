"""bench latency (bench/job/latency.py) on the CPU, its GPU timing replaced by a clock that charges each call by what it runs: the
still-image variant (latency_still.json), Obj-MF-Overlap timed as flops.multi_costs counts it, the policies taken from flops.json, DINOv3-B's
ADE20K whole-image rows, and the capturable glimpses of bench/job/tokens.py against the avit package's own."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from bench import policies  # noqa: E402
from bench.job import flops, latency, tokens  # noqa: E402

LOOK, READ = 1.0, 0.1                 # the fake clock: ms per look and canvas update, ms per read
MULTI_BASE, MULTI_FIX = 0.5, 0.25     # a look of F fixations: MULTI_BASE + MULTI_FIX x F per canvas update

ENTRY = '''
import torch

CALLS = []


class Glimpser:
    fov = encoder = None


class Inner:                    # avit's Model: passes read at each look, beside its glimpser
    def __init__(self):
        self.glimpser, self.passes = Glimpser(), 3


class Entry:
    def __init__(self):
        self.model = Inner()

    def run(self, scenes, fixations, counts, state=None, return_canvas=True, standardised=False, **token_sets):
        CALLS.append({"looks": fixations.shape[1], "fixations": fixations.shape[2] if fixations.dim() == 4 else 1, "reads": len(counts),
                      "passes": self.model.passes, "case": token_sets.get("case")})
        return {"features": torch.zeros(len(scenes), len(counts), 32, 32, 768), "state": state}


def load(path, device="cuda"):
    return Entry()
'''


def clock(module: str):
    """captured and timed for latency.py: run the call once and charge it by the fake entry's record of it."""
    def charge(fn):
        out = fn()
        call = sys.modules[module].CALLS[-1]
        if call["case"]:
            ms = call["passes"] * (MULTI_BASE + MULTI_FIX * call["fixations"]) + READ * call["reads"]
        else:
            ms = call["passes"] * LOOK * call["looks"] + READ * call["reads"]
        return ms, out
    return (lambda fn, repeats=0: charge(fn)), (lambda fn, repeats=0: 2 * charge(fn)[0])


@pytest.fixture
def cpu_timing(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(latency, "device_name", lambda: {"device": "test", "torch": torch.__version__, "batch": 1})
    plain = latency.Adapter
    monkeypatch.setattr(latency, "Adapter", lambda folder, record, device: plain(folder, record, "cpu"))


def write_model(tmp_path: Path, module: str, record: dict, flops_sets: dict[str, list[str]]) -> tuple[Path, Path, Path]:
    folder = tmp_path / "folder"
    (folder / "code").mkdir(parents=True)
    (folder / "code" / f"{module}.py").write_text(ENTRY)
    record_file = tmp_path / "model.json"
    record_file.write_text(json.dumps({"model_id": "fake", "scene_px": 512, "output_grid": 32, "entry": module, **record}))
    results = tmp_path / "results" / "fake"
    (results / "flops").mkdir(parents=True)
    for name, names in flops_sets.items():
        (results / "flops" / name).write_text(json.dumps({"policies": {p: {} for p in names}}))
    return record_file, folder, results / "latency" / "latency.json"


@pytest.mark.skipif(flops.tracker_data() is None, reason="no tracker boxes (bench/items/boxes)")
def test_the_still_variant_and_obj_mf_are_timed_as_their_flops_are_counted(tmp_path, monkeypatch, cpu_timing):
    module = "fake_latency_entry_still"
    record_file, folder, out = write_model(tmp_path, module, {"still_passes": 1},
                                           {"flops.json": ["R-IID", "C2F", "Obj", "Obj-MF-Overlap"], "flops_still.json": ["R-IID", "C2F"]})
    captured, timed = clock(module)
    monkeypatch.setattr(latency, "captured", captured)
    monkeypatch.setattr(latency, "timed", timed)
    assert latency.main(["--record", str(record_file), "--model-folder", str(folder), "--out", str(out)]) == 0
    tracker = flops.tracker_data()["ms_per_frame"]

    video = json.loads(out.read_text())
    assert set(video["policies"]) == {"R-IID", "C2F", "Obj", "Obj-MF-Overlap"} and "passes" not in video     # flops.json's set, no more
    assert video["per_look_ms"] == pytest.approx(3 * LOOK) and video["read_ms"] == pytest.approx(READ)      # the checkpoint's 3 passes
    assert video["policies"]["Obj"]["read_ms"] == pytest.approx(READ + tracker)
    multi = video["policies"]["Obj-MF-Overlap"]     # per fixation: a look of F fixations less the read, over F; the dearest F (here F = 1)
    per = {f: 3 * (MULTI_BASE + MULTI_FIX * f) / f for f in (1, 2, policies.MAX_FIXATIONS)}
    assert multi["per_fixation_by_count"] == {str(f): pytest.approx(v) for f, v in per.items()}
    assert multi["per_look_ms"] == pytest.approx(max(per.values())) and multi["read_ms"] == pytest.approx(READ + tracker)
    assert multi["replay_vs_eager_max_diff"] == 0.0

    still = json.loads(out.with_name("latency_still.json").read_text())
    assert still["passes"] == 1 and set(still["policies"]) == {"R-IID", "C2F"}      # flops_still.json's set, at still_passes
    assert still["per_look_ms"] == pytest.approx(LOOK) and still["read_ms"] == pytest.approx(READ)
    assert set(still) - {"passes"} == set(video) - {"capture_aids", "policies_not_timed"}


def test_a_model_without_still_passes_gets_no_still_variant(tmp_path, monkeypatch, cpu_timing):
    module = "fake_latency_entry_plain"
    record_file, folder, out = write_model(tmp_path, module, {}, {"flops.json": ["R-IID", "F-IID"]})
    captured, timed = clock(module)
    monkeypatch.setattr(latency, "captured", captured)
    monkeypatch.setattr(latency, "timed", timed)
    assert latency.main(["--record", str(record_file), "--model-folder", str(folder), "--out", str(out)]) == 0
    assert set(json.loads(out.read_text())["policies"]) == {"R-IID", "F-IID"}
    assert not out.with_name("latency_still.json").exists()


def test_the_ade_whole_inputs_are_those_of_the_flops_rows():
    """The size list gives DINOv3-B's input for each of the 2,000 validation images; FLOPs at those inputs (flops.json's fit) average
    to the one_pass values of the ADE20K whole-image rows."""
    table = json.loads((Path(latency.__file__).resolve().parents[2] / "flops.json").read_text())["one_pass"]
    fit = lambda n: 0.17142 * n + 3.6864e-5 * n * n + 0.85      # flops.json notes, "DINOv3-B whole images"  # noqa: E731
    for short in (512, 256, 128):
        inputs = latency.ade_whole_inputs(short)
        assert sum(inputs.values()) == 2000
        assert all(min(h, w) == short and h % 16 == 0 and w % 16 == 0 for h, w in inputs)
        mean = sum(fit(h * w / 256) * n for (h, w), n in inputs.items()) / 2000
        assert mean == pytest.approx(table[f"DINOv3-B ADE whole {short}"], abs=0.05)
    assert latency.teacher_inputs("DINOv3-B 480x864") == {(480, 864): 1}
    assert latency.teacher_inputs("PE-Spatial-B 512x512") == {(512, 512): 1} and latency.teacher_label("DINOv2-B 256x256") == "DINOv2-B"
    assert latency.teacher_inputs("SAM 2.1-t frame") is None and latency.teacher_label("SAM 2.1-t frame") is None


def test_the_teacher_times_each_input_size_once_and_weights_the_mean(monkeypatch):
    timed_sizes = []

    def captured(fn, repeats=0):
        image = fn()
        timed_sizes.append(tuple(image.shape[-2:]))
        return image.shape[-2] * image.shape[-1] / 1e4, image

    loads = []
    monkeypatch.setattr(latency, "load_teacher_for", lambda label, device: loads.append(label) or (lambda image: image))
    monkeypatch.setattr(latency, "captured", captured)
    monkeypatch.setattr(latency, "timed", lambda fn, repeats=0: 2 * fn().shape[-2] * fn().shape[-1] / 1e4)
    names = ["DINOv3-B 512x512", "DINOv3-B ADE whole 512", "PE-Spatial-B 512x512", "SAM 2.1-t frame"]
    gpu, wall, detail = latency.measure_teacher(names, "cpu")
    inputs = latency.ade_whole_inputs(512)
    assert set(gpu) == set(wall) == {"DINOv3-B 512x512", "DINOv3-B ADE whole 512", "PE-Spatial-B 512x512"}
    assert loads == ["DINOv3-B", "PE-Spatial-B"]                              # each teacher loaded once
    assert len(timed_sizes) == len(inputs) + 1                                 # DINOv3's 512 x 512 is one of the ADE20K inputs: timed once
    assert gpu["PE-Spatial-B 512x512"] == pytest.approx(512 * 512 / 1e4)
    expected = sum(h * w / 1e4 * n for (h, w), n in inputs.items()) / 2000
    assert gpu["DINOv3-B ADE whole 512"] == pytest.approx(expected, abs=1e-4) and wall["DINOv3-B ADE whole 512"] == pytest.approx(2 * expected, abs=1e-3)
    assert gpu["DINOv3-B 512x512"] == pytest.approx(512 * 512 / 1e4)
    assert detail["DINOv3-B ADE whole 512"]["images"] == 2000 and sum(v["images"] for v in detail["DINOv3-B ADE whole 512"]["inputs"].values()) == 2000


# The capturable glimpses against the avit package of this repository (the drop of tokens outside the scene, token sets).

def avit():
    root = Path(__file__).resolve().parents[2]
    if not (root / "avit" / "tokensets.py").exists():
        pytest.skip("no avit package beside the benchmark")
    sys.path.insert(0, str(root))
    try:
        from avit import encoder, fovea, tokensets
    except ImportError as error:
        pytest.skip(f"avit does not import here: {error}")
    finally:
        sys.path.remove(str(root))
    return encoder, fovea, tokensets


class Encoder:                    # the encoder's call, given back: what the glimpser hands it
    def __call__(self, tok, valid, idx=None, add=None, size=None, ctr=None, with_cls=False):
        return {"tok": tok, "valid": valid, "idx": idx, "add": add, "size": size, "ctr": ctr}


def test_the_drop_glimpser_hands_the_encoder_what_the_package_does():
    encoder, fovea, _ = avit()
    fov = fovea.Fovea("cpu")
    own = encoder.Glimpser(fov, Encoder(), model=None, drop=True)
    cut = tokens.DropGlimpser(types.SimpleNamespace(glimpser=own))
    S = fov.frame.scene
    scenes = torch.randint(0, 256, (2, 3, S, S), dtype=torch.uint8, generator=torch.Generator().manual_seed(0))
    for pair in ([[0, 0], [S // 2, S // 2]], [[S - 1, 3], [40, S - 9]], [[S // 3, S - 1], [S - 1, S - 1]]):
        fix = torch.tensor(pair, dtype=torch.long)
        expected, g_expected = own(scenes, fix)
        cut.counts = cut.count(fix[:, None])
        found, g_found = cut(scenes, fix)
        assert not cut.counts
        for key in ("tok", "valid", "idx"):
            assert torch.equal(found[key], expected[key]), key
        assert found["add"] is None and found["size"] is None
        assert g_found.keys() == g_expected.keys() and all(torch.equal(g_found[k], g_expected[k]) for k in g_expected)


def test_host_tokens_are_the_package_tokens():
    _, _, tokensets = avit()
    S, rng = 512, np.random.default_rng(0)
    scenes = torch.randint(0, 256, (2, 3, S, S), dtype=torch.uint8, generator=torch.Generator().manual_seed(1))
    for count, zoom in ((1, 1.0), (policies.MAX_FIXATIONS, 1.0), (2, 0.5)):
        fixations = rng.integers(0, S, (2, count, 2))
        layouts = [tokensets.make_layout(policies.MULTI_CASE, fixations[b], zoom, np.random.default_rng(b), S) for b in range(2)]
        expected, found = tokensets.tokens(scenes, layouts), tokens.host_tokens(tokensets, scenes, layouts)
        assert torch.equal(found[0], expected[0]) and torch.equal(found[2], expected[2]) and torch.equal(found[3], expected[3])
        assert found[1].keys() == expected[1].keys() and all(torch.equal(found[1][k], expected[1][k]) for k in expected[1])
