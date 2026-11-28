"""Teachers other than DINOv3 ViT-B/16 (bench/teachers.py): the record names its teacher, and everything the benchmark runs beside the
model (heads kept on teacher features, teacher rows, the viewer's teacher side, the checks of raw outputs) is that teacher's. Nothing
here reaches a network or the cluster."""
from __future__ import annotations

import json
import subprocess

import numpy as np
import pytest
import torch

from bench import config, dispatch, record, site, teachers, view, viewer_data
from bench.job import checks
from bench.job import teacher as job_teacher

DINO, PE = teachers.DINOV3_VITB16, teachers.PE_SPATIAL_B16


class Echo(torch.nn.Module):
    """A stand-in teacher network: zeros of the right shape for its patch size."""
    def forward(self, x):
        side = x.shape[-1] // self.patch
        return {"patch": torch.zeros(len(x), side * side, 4), "cls": x.flatten(1).mean(1, keepdim=True), "input": x}

MODEL = "m@1~abcdef12"
EPISODE = {"kind": "glances", "warmup_max": 8, "graded": 8, "stay": 0.3, "policy": "U-IID"}


@pytest.fixture(autouse=True)
def settings(monkeypatch):
    monkeypatch.setattr(config, "CLUSTER_HOST", "cluster")
    monkeypatch.setattr(config, "CLUSTER_ROOT", "/cluster/bench")
    monkeypatch.setattr(dispatch, "HEADS", "/cluster/bench/heads")
    for key in config.CLUSTER:
        monkeypatch.setitem(config.CLUSTER, key, f"/cluster/{key}")
    for task in config.DATA:
        monkeypatch.setitem(config.DATA, task, f"/cluster/data/{task}")


def model(root, model_id: str, teacher: str | None, **fields) -> dict:
    rec = {"model_id": model_id, "name": model_id.split("@")[0], "step": 1, "model_key": model_id.split("@")[0], "source": "cluster:/projects/x/m",
           "train_episode": EPISODE, "has_cls": True, **fields}
    if teacher is not None:
        rec["teacher"] = teacher
    (root / "models" / model_id).mkdir(parents=True)
    (root / "models" / model_id / "model.json").write_text(json.dumps(rec))
    return rec


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("BENCH_ROOT", str(tmp_path))
    return tmp_path


def test_a_record_without_a_teacher_is_dinov3s_and_an_unknown_one_stops():
    assert teachers.of({}) is DINO and teachers.of({"teacher": "pe_spatial_b16"}) is PE
    with pytest.raises(SystemExit, match="unknown teacher"):
        teachers.of({"teacher": "clip_b16"})
    assert teachers.label("{teacher}, centre square 512²", PE) == "PE-Spatial-B, centre square 512²"
    assert PE.px(32) == 512 and PE.normalisation == "mean 0.5, std 0.5" and DINO.normalisation == "ImageNet mean and std"


def test_the_record_takes_the_teacher_from_meta_or_fields(tmp_path):
    folder = tmp_path / "folder"
    (folder / "outputs").mkdir(parents=True)
    meta = {"run": "r", "step": 3, "scene_px": 512, "output_grid": 32, "look_kind": "fixation", "tokens_per_look": 172}
    (folder / "outputs" / "meta.json").write_text(json.dumps(meta))
    (folder / "outputs" / "index.csv").write_text("scene_id\n")      # what identifies a folder without weights
    assert record.build(folder, "here", {})["teacher"] == "dinov3_vitb16"      # named in full, the default included
    (folder / "outputs" / "meta.json").write_text(json.dumps({**meta, "teacher": "pe_spatial_b16"}))
    assert record.build(folder, "here", {})["teacher"] == "pe_spatial_b16"
    with pytest.raises(SystemExit, match="unknown teacher"):
        record.build(folder, "here", {"teacher": "nope"})
    fields = tmp_path / "fields.json"
    fields.write_text(json.dumps({"teacher": "nope"}))
    with pytest.raises(SystemExit, match="unknown teacher"):
        record.load_fields(fields)
    assert record.REFERENCES["canvit_b_released"]["teacher"] == "dinov3_vitb16"


def test_kept_heads_are_the_teachers_own_and_dinov3s_stay_where_they_were():
    assert dispatch.teacher_probe("ssv2") == "/cluster/bench/heads/ssv2_attentive_probe_square_152022_20_2.pt"      # unchanged for DINOv3
    assert dispatch.teacher_probe("ssv2_whole", PE) == "/cluster/bench/heads/pe_spatial_b16/ssv2_attentive_probe_squash_152022_20_2.pt"
    assert dispatch.teacher_head("nyu", PE) == "/cluster/bench/heads/pe_spatial_b16/nyu_square_teacher_head_direct_38400.pt"
    assert dispatch.teacher_head("ade_square", PE) == "/cluster/bench/heads/pe_spatial_b16/ade_teacher_probe_square_40000.pt"
    assert dispatch.teacher_head("ade", DINO) is None      # DINOv3's ADE20K probe is released
    assert dispatch.teacher_head("davis", PE) is None
    assert any(p.name == "teachers.py" for p in dispatch.code_files())     # the job code imports it on the cluster


def test_a_new_teachers_heads_are_planned_for_and_dinov3s_are_assumed_kept(monkeypatch):
    asked = []

    def fake_remote(command, **kwargs):
        asked.append(command[-1])
        return subprocess.CompletedProcess(command, 1, "", "")       # nothing kept

    monkeypatch.setattr(dispatch, "remote", fake_remote)
    plans = dispatch.plan({"model_id": MODEL}, ["nyu", "ade_square", "davis"], {})
    dispatch.add_teacher_probe_training(plans, check=True, teacher=PE)
    hours = {p["task"]: p["gpu_hours"] for p in plans}
    assert hours["nyu"] == dispatch.MODEL_GPU_HOURS.get("nyu", dispatch.GPU_HOURS["nyu"]) + dispatch.TEACHER_HEAD_HOURS["nyu"]
    assert hours["ade_square"] == dispatch.GPU_HOURS["ade_square"] + dispatch.TEACHER_HEAD_HOURS["ade_square"]
    assert "PE-Spatial-B" in plans[0]["note"] and all("pe_spatial_b16" in path for path in asked)
    asked.clear()
    plans = dispatch.plan({"model_id": MODEL}, ["nyu", "ade_square"], {})
    dispatch.add_teacher_probe_training(plans, check=True, teacher=DINO)
    assert not asked and all("note" not in p for p in plans)


def test_imagenet_is_left_out_for_a_teacher_without_a_classifier(root, monkeypatch, capsys):
    model(root, MODEL, "pe_spatial_b16")
    (root / "results" / MODEL / "flops").mkdir(parents=True)
    (root / "results" / MODEL / "flops" / "flops.json").write_text("{}")
    dispatch.run(MODEL, ["imagenet", "davis"], "", go=False)
    out = capsys.readouterr().out
    assert "no released ImageNet-1k classifier" in out and "bench_imagenet" not in out and "bench_davis" in out


def test_teacher_rows_are_one_per_teacher_and_valued_from_its_own_models():
    rows = [{"label": "{teacher}, centre square 512²", "kind": "measured", "from_teacher": {"own_setting": False}, "flops": {"one_pass": "{teacher} 512x512"}},
            {"label": "{teacher}, 512 px (this system)", "kind": "measured", "from_teacher": {"own_setting": False, "except": ["dinov3_vitb16"]}}]
    full = {"n_items": 30, "n_expected": 30, "own_setting": False, "off_protocol": False}
    models = [{**full, "teacher_same_samples": 61.0, "teacher": "pe_spatial_b16"}, {**full, "teacher_same_samples": 67.9, "teacher": "dinov3_vitb16"},
              {**full, "teacher_same_samples": 50.0}]      # a row without a teacher field: DINOv3's
    found = site.measured_rows("davis", rows, models)
    assert [(r["label"], r["value"], r["teacher"]) for r in found] == [
        ("DINOv3-B, centre square 512²", 67.9, "dinov3_vitb16"), ("PE-Spatial-B, centre square 512²", 61.0, "pe_spatial_b16"),
        ("PE-Spatial-B, 512 px (this system)", 61.0, "pe_spatial_b16")]
    assert found[1]["flops"] == {"one_pass": "PE-Spatial-B 512x512"} and all("from_teacher" not in r for r in found)
    assert site.measured_rows("davis", rows[:1], [models[0]])[0]["label"].startswith("PE-Spatial-B")      # no DINOv3 model: no DINOv3 row


def test_the_page_groups_models_and_baselines_by_teacher(root):
    """The Teacher dropdown (bench.js) shows one teacher's models and baselines only: every model, series and baseline row carries the
    teacher it belongs to, a baseline of no teacher none (shown in every group), and the CanViT paper's curves are DINOv3-B's."""
    model(root, "a@1~00000001", None)
    assert site.teacher_groups([{"teacher": "dinov3_vitb16"}]) == {"dinov3_vitb16": {"label": "DINOv3-B", "name": "DINOv3 ViT-B/16"}}
    model(root, "b@1~00000002", "pe_spatial_b16")
    index = site.build()
    assert list(index["teachers"]) == ["dinov3_vitb16", "pe_spatial_b16"] and index["curves_teacher"] == "dinov3_vitb16"
    assert {m["model_id"]: m["teacher"] for m in index["models"]}["a@1~00000001"] == "dinov3_vitb16"      # a record without one: DINOv3's
    of = lambda key: {r["label"]: r.get("teacher") for r in index["tasks"][key]["rows"] if r["kind"] != "model"}
    assert of("davis_whole")["DINOv3-B, short side 512, aspect kept"] == "dinov3_vitb16" and of("davis_whole")["SAM 2.1-b+"] is None
    assert of("ade")["released CanViT-B c64, C2F t=20"] == "dinov3_vitb16" and of("ade")["AdaGlimpse, 8 glimpses"] is None
    assert of("nyu_whole")["DINOv3-S"] == "dinov3_vitb16"
    series = {s["name"]: s.get("teacher") for s in index["tasks"]["ade"]["flops_series"]}
    assert series["CanViT-B c64, C2F"] == "dinov3_vitb16" and series["AdaGlimpse"] is None and series["DINOv3-B, 512 px, 512² squash (CanViT's way)"] == "dinov3_vitb16"
    for row in site.baselines()["tasks"]["davis"]["rows"]:      # a {teacher} row is every teacher's: measured_rows gives each copy its own
        assert "teacher" not in row or "from_teacher" not in row


def test_a_models_teacher_side_comes_only_from_models_of_its_teacher(root):
    for model_id, teacher in (("a@1~00000001", "dinov3_vitb16"), ("b@1~00000002", "pe_spatial_b16")):
        model(root, model_id, teacher)
        folder = root / "results" / model_id / "davis"
        (folder / "shared").mkdir(parents=True)
        (folder / "shared" / "bear.npz").write_bytes(b"x")
    pe_file = root / "results" / "b@1~00000002" / "davis" / "shared" / "bear.npz"
    assert viewer_data.shared_file("davis", "bear", "pe_spatial_b16") == pe_file
    assert viewer_data.shared_file("davis", "bear", "dinov3_vitb16") != pe_file
    assert viewer_data.teacher_of("b") == "pe_spatial_b16" and viewer_data.teacher_of("a") == "dinov3_vitb16"
    assert view.base_path("davis", "bear") == view.base_path("davis", "bear", "dinov3_vitb16") == config.viewer_dir() / "davis" / "base" / "bear.rrd"
    assert view.base_path("davis", "bear", "pe_spatial_b16") == config.viewer_dir() / "davis" / "base" / "pe_spatial_b16" / "bear.rrd"
    assert view.teacher_cost("tracking", "pe_spatial_b16") == pytest.approx(214.05) and view.teacher_cost("action") == pytest.approx(47.15)


def test_the_wrapped_teacher_takes_the_tasks_input_and_normalises_it_its_own_way():
    """Every task builds ImageNet-normalised input at the protocol's side; a wrapped teacher sees its own normalisation, and a teacher
    with another patch size is resized so that its map has the protocol's cells."""
    pixels = torch.rand(2, 3, 64, 64)
    imagenet = (pixels - torch.tensor(teachers.IMAGENET_MEAN).view(1, 3, 1, 1)) / torch.tensor(teachers.IMAGENET_STD).view(1, 3, 1, 1)
    net = Echo()
    net.patch = 16
    seen = {}
    net.register_forward_hook(lambda module, args, out: seen.update(x=args[0]))
    out = job_teacher.Wrapped(PE, net)(imagenet)
    assert torch.allclose(seen["x"], (pixels - 0.5) / 0.5, atol=1e-5) and out.patches.shape == (2, 16, 4)
    fourteen = teachers.Teacher(id="t14", label="T14", name="T14", dim=4, patch=14, mean=(0.5,) * 3, std=(0.5,) * 3, has_cls=False, weights="-")
    net.patch = 14
    out = job_teacher.Wrapped(fourteen, net)(imagenet)
    assert seen["x"].shape[-1] == 56 and out.patches.shape == (2, 16, 4) and out.cls is None      # 4 x 4 cells, as at 64 px with patch 16


def test_the_wrapped_pe_spatial_gives_pe_spatials_features():
    from bench.job import pe_spatial

    torch.manual_seed(0)
    net = pe_spatial.PE().eval()
    for p in net.parameters():
        torch.nn.init.normal_(p, std=0.02)
    pixels = torch.rand(1, 3, 64, 64)
    imagenet = (pixels - torch.tensor(teachers.IMAGENET_MEAN).view(1, 3, 1, 1)) / torch.tensor(teachers.IMAGENET_STD).view(1, 3, 1, 1)
    with torch.no_grad():
        wrapped = job_teacher.Wrapped(PE, net)(imagenet)
        direct = net((pixels - 0.5) / 0.5)
    assert torch.allclose(wrapped.patches, direct["patch"], atol=1e-4) and torch.allclose(wrapped.cls, direct["cls"], atol=1e-4)


def test_dinov2_is_a_teacher_seen_at_14_px_a_cell_by_area_averaging():
    dv2 = teachers.of({"teacher": "dinov2_vitb14_reg"})
    assert dv2 is teachers.DINOV2_VITB14_REG and dv2.patch == 14 and dv2.px(32) == 448 and dv2.px(16) == 224 and dv2.resize == "area"
    assert DINO.resize == PE.resize == "bilinear" and dv2.heads == "dinov2_vitb14_reg" and not dv2.imagenet_classifier
    pixels = torch.rand(2, 3, 64, 64)
    imagenet = (pixels - torch.tensor(teachers.IMAGENET_MEAN).view(1, 3, 1, 1)) / torch.tensor(teachers.IMAGENET_STD).view(1, 3, 1, 1)
    seen = {}
    net = Echo()
    net.patch = 14
    net.register_forward_hook(lambda module, args, out: seen.update(x=args[0]))
    out = job_teacher.Wrapped(dv2, net)(imagenet)
    want = torch.nn.functional.interpolate(imagenet, size=(56, 56), mode="area")     # ImageNet's normalisation is DINOv2's own
    assert seen["x"].shape[-1] == 56 and torch.allclose(seen["x"], want, atol=1e-5) and out.patches.shape == (2, 16, 4)


def test_the_wrapped_dinov2_gives_dinov2s_features_and_loads_its_release_layout(tmp_path):
    save_file = pytest.importorskip("safetensors.torch").save_file    # the cluster's environment has it; a bare test one may not

    from bench.job import dinov2

    torch.manual_seed(0)
    net = dinov2.DINOv2().eval()
    for p in net.parameters():
        torch.nn.init.normal_(p, std=0.02)
    sd = net.state_dict()
    hf = {"embeddings.cls_token": sd["cls_token"], "embeddings.register_tokens": sd["register_tokens"],
          "embeddings.position_embeddings": sd["pos_embed"], "embeddings.mask_token": sd["mask_token"],
          "embeddings.patch_embeddings.projection.weight": sd["patch_embed.proj.weight"],
          "embeddings.patch_embeddings.projection.bias": sd["patch_embed.proj.bias"],
          "layernorm.weight": sd["norm.weight"], "layernorm.bias": sd["norm.bias"]}
    for i in range(12):
        a, b = f"blocks.{i}.", f"encoder.layer.{i}."
        for n, part in zip(("query", "key", "value"), sd[a + "attn.qkv.weight"].chunk(3)):
            hf[b + f"attention.attention.{n}.weight"] = part
        for n, part in zip(("query", "key", "value"), sd[a + "attn.qkv.bias"].chunk(3)):
            hf[b + f"attention.attention.{n}.bias"] = part
        for mine, theirs in (("norm1", "norm1"), ("norm2", "norm2"), ("mlp.fc1", "mlp.fc1"), ("mlp.fc2", "mlp.fc2"),
                             ("attn.proj", "attention.output.dense")):
            hf[b + theirs + ".weight"], hf[b + theirs + ".bias"] = sd[a + mine + ".weight"], sd[a + mine + ".bias"]
        hf[b + "layer_scale1.lambda1"], hf[b + "layer_scale2.lambda1"] = sd[a + "ls1.gamma"], sd[a + "ls2.gamma"]
    save_file({k: v.contiguous() for k, v in hf.items()}, str(tmp_path / "model.safetensors"))
    loaded = dinov2.load(tmp_path / "model.safetensors")
    pixels = torch.rand(1, 3, 64, 64)
    imagenet = (pixels - torch.tensor(teachers.IMAGENET_MEAN).view(1, 3, 1, 1)) / torch.tensor(teachers.IMAGENET_STD).view(1, 3, 1, 1)
    with torch.no_grad():
        wrapped = job_teacher.Wrapped(teachers.DINOV2_VITB14_REG, loaded)(imagenet)
        direct = net(torch.nn.functional.interpolate(imagenet, size=(56, 56), mode="area"))
    assert wrapped.patches.shape == (1, 16, 768) and torch.allclose(wrapped.patches, direct["patch"], atol=1e-5)
    assert torch.allclose(wrapped.cls, direct["cls"], atol=1e-5)


def test_the_raw_space_check_holds_a_model_to_its_teachers_floor():
    rng = np.random.default_rng(0)
    other = rng.normal(size=(4, 4, 8)) + 1.0
    features = other[None] * 0.3 + rng.normal(size=(2, 4, 4, 8))
    value = checks.raw_space(features, other)["cosine_other_video"]
    assert checks.raw_space(features, other, floor=value - 0.01)["ok"] and not checks.raw_space(features, other, floor=value + 0.01)["ok"]
    assert checks.raw_space(features, other)["floor"] == checks.RAW_FLOOR == DINO.raw_floor


def test_dinov3_s_is_canvits_dinov3_teacher_on_its_own_release_with_its_own_heads(monkeypatch):
    import sys
    import types

    calls = []

    class Net:
        embed_dim = 384

    fake = types.ModuleType("canvit_pytorch.teacher")
    fake.load_teacher = lambda repo, device: calls.append(repo) or Net()
    monkeypatch.setitem(sys.modules, "canvit_pytorch", types.ModuleType("canvit_pytorch"))
    monkeypatch.setitem(sys.modules, "canvit_pytorch.teacher", fake)
    spec = teachers.get("dinov3_vits16")
    assert isinstance(job_teacher.load(spec, "cpu"), Net)
    assert calls == ["facebook/dinov3-vits16-pretrain-lvd1689m"] and spec.weights.startswith(calls[0])
    assert (spec.dim, spec.patch, spec.has_cls, spec.heads, spec.ade_probe, spec.imagenet_classifier) == (384, 16, True, "dinov3_vits16", "", "")
    one_pass = json.loads((config.CODE_ROOT / "flops.json").read_text())["one_pass"]
    assert {f"{spec.label} 512x512", f"{spec.label} 256x256"} <= set(one_pass)


def imagenet_of(pixels):
    return (pixels - torch.tensor(teachers.IMAGENET_MEAN).view(1, 3, 1, 1)) / torch.tensor(teachers.IMAGENET_STD).view(1, 3, 1, 1)


def test_ibot_and_cradio_are_16_px_teachers_with_their_own_heads_and_no_classifier():
    ib, cr = teachers.of({"teacher": "ibot_vitb16"}), teachers.of({"teacher": "cradio_v3_b"})
    assert ib is teachers.IBOT_VITB16 and cr is teachers.CRADIO_V3_B
    assert ib.patch == cr.patch == 16 and ib.px(32) == cr.px(32) == 512 and ib.dim == cr.dim == 768
    assert (ib.heads, cr.heads) == ("ibot_vitb16", "cradio_v3_b") and not ib.imagenet_classifier and not cr.imagenet_classifier
    assert ib.has_cls and not cr.has_cls and ib.normalisation == "ImageNet mean and std" and cr.mean == teachers.CLIP_MEAN
    assert dispatch.teacher_heads(ib) == "/cluster/bench/heads/ibot_vitb16" and dispatch.teacher_heads(cr) == "/cluster/bench/heads/cradio_v3_b"


def test_the_wrapped_ibot_gives_ibots_features_and_loads_its_release_layout(tmp_path):
    from bench.job import ibot

    torch.manual_seed(0)
    net = ibot.IBOT().eval()
    for p in net.parameters():
        torch.nn.init.normal_(p, std=0.02)
    release = {f"backbone.{k}": v for k, v in net.state_dict().items()}       # the teacher file: a multi-crop wrapper's names
    release["head.mlp.0.weight"] = torch.zeros(4, 768)                        # its projection head, training only
    torch.save({"state_dict": release}, tmp_path / "checkpoint_teacher.pth")
    loaded = ibot.load(tmp_path / "checkpoint_teacher.pth")
    pixels = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        wrapped = job_teacher.Wrapped(teachers.IBOT_VITB16, loaded)(imagenet_of(pixels))
        direct = net(imagenet_of(pixels))
    assert wrapped.patches.shape == (1, 16, 768) and torch.allclose(wrapped.patches, direct["patch"], atol=1e-5)
    assert torch.allclose(wrapped.cls, direct["cls"], atol=1e-5)
    # the 14 x 14 table to a 4 x 4 grid by iBOT's scale factor (4 + 0.1) / 14, not to a size
    want = torch.nn.functional.interpolate(net.pos_embed[0, 1:].view(14, 14, -1).permute(2, 0, 1)[None], scale_factor=(4.1 / 14, 4.1 / 14),
                                           mode="bicubic")
    assert torch.equal(net.pos_grid(4, 4)[1:], want[0].permute(1, 2, 0).reshape(16, -1))
    release["blocks.0.extra"] = torch.zeros(1)
    torch.save({"state_dict": release}, tmp_path / "other.pth")
    with pytest.raises(AssertionError):
        ibot.load(tmp_path / "other.pth")


def test_the_wrapped_cradio_gives_cradios_features_and_loads_its_release_layout(tmp_path):
    save_file = pytest.importorskip("safetensors.torch").save_file    # the cluster's environment has it; a bare test one may not

    from bench.job import cradio

    torch.manual_seed(0)
    net = cradio.CRADIO().eval()
    for p in net.parameters():
        torch.nn.init.normal_(p, std=0.02)
    sd, M, g = net.state_dict(), cradio.M, cradio.M + "patch_generator."
    release = {g + "embedder.weight": sd["embedder.weight"].reshape(768, -1), g + "pos_embed": sd["pos_embed"],
               g + "cls_token.token": sd["prefix"], M + "reg_token": torch.zeros(1, 4, 768),
               "radio_model.summary_idxs": torch.tensor([0, 1, 2]),
               "radio_model.input_conditioner.norm_mean": torch.tensor(cradio.CLIP_MEAN).view(3, 1, 1),
               "radio_model.input_conditioner.norm_std": torch.tensor(cradio.CLIP_STD).view(3, 1, 1)}
    for i in range(12):
        for k, v in sd.items():
            if k.startswith(f"blocks.{i}."):
                release[M + k.replace(".gamma", ".grandma")] = v                # the released file's name for the layer scales
    save_file({k: v.contiguous() for k, v in release.items()}, str(tmp_path / "model.safetensors"))
    loaded = cradio.load(tmp_path / "model.safetensors")
    pixels = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        wrapped = job_teacher.Wrapped(teachers.CRADIO_V3_B, loaded)(imagenet_of(pixels))
        clip = (pixels - torch.tensor(cradio.CLIP_MEAN).view(1, 3, 1, 1)) / torch.tensor(cradio.CLIP_STD).view(1, 3, 1, 1)
        direct = net(clip)
    assert wrapped.patches.shape == (1, 16, 768) and torch.allclose(wrapped.patches, direct["patch"], atol=1e-4) and wrapped.cls is None
    # the 128 x 128 table to a 4 x 4 grid: bilinear with aligned corners to the larger side, then the grid's window
    t = net.pos_embed[0].view(128, 128, -1).permute(2, 0, 1)[None]
    want = torch.nn.functional.interpolate(t, size=(4, 4), mode="bilinear", align_corners=True)
    assert torch.allclose(net.pos_grid(4, 4), want[0].permute(1, 2, 0).reshape(16, -1))


def test_ibots_weights_come_from_its_heads_folder_checked_by_sha256(tmp_path, monkeypatch):
    import hashlib

    folder = tmp_path / "ibot_vitb16" / "weights"
    folder.mkdir(parents=True)
    (folder / "checkpoint_teacher.pth").write_bytes(b"weights")
    monkeypatch.delenv("BENCH_HEADS", raising=False)
    with pytest.raises(SystemExit, match="BENCH_HEADS is not set"):
        job_teacher.weights_path(teachers.IBOT_VITB16)
    monkeypatch.setenv("BENCH_HEADS", str(tmp_path))
    with pytest.raises(SystemExit, match="sha256"):
        job_teacher.weights_path(teachers.IBOT_VITB16)
    monkeypatch.setitem(job_teacher.FILES, "ibot_vitb16", ("checkpoint_teacher.pth", hashlib.sha256(b"weights").hexdigest()))
    assert job_teacher.weights_path(teachers.IBOT_VITB16) == folder / "checkpoint_teacher.pth"


def test_raw_space_is_judged_against_the_models_teachers_floor_from_the_kept_cosine():
    kept = {"cosine_other_video": 0.1, "ok": False, "floor": 0.2}      # written by a job under DINOv3's floor
    assert not checks.verdict("raw_space", kept) and checks.verdict("raw_space", kept, raw_floor=0.05)
    assert not checks.verdict("raw_space", kept, raw_floor=0.2) and checks.verdict("raw_space", {"ok": True}, raw_floor=0.5)
    results = [{"checks": {"raw_space": {"a": dict(kept), "b": {"cosine_other_video": 0.3, "ok": True, "floor": 0.2}}}}]
    assert site.check_failures(results) == {"raw_space": (1, 2)} and site.check_failures(results, 0.05) == {}
