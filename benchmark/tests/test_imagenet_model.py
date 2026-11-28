"""ImageNet for a handed-over model: its out["cls"] after every glimpse goes through the teacher's classifier.
CanViT's packages, the Hub and ImageNet are replaced by stand-ins, so this runs on the CPU with no network."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import types

import numpy as np
from PIL import Image
import pytest

torch = pytest.importorskip("torch")

S, G, D, CLASSES = 64, 32, 768, 4

# Class c's CLS is the unit vector on channel c, so the stand-in classifier (identity on the first CLASSES channels) reads it back.
# The stand-in model returns its CLS on the true class from its second glimpse on, and on class 0 before that.
FAKE_MODEL = """
import torch

class Model:
    labels = {}
    def run(self, scenes, fixations, counts, state=None, return_canvas=True, standardised=False):
        seen = (0 if state is None else state) + fixations.shape[1]
        brightness = scenes.float().mean((1, 2, 3)).round().long() // 60      # the stand-in images encode their class in their grey level
        cls = torch.zeros(len(scenes), len(counts), 768)
        cls[torch.arange(len(scenes)), :, brightness if seen >= 2 else torch.zeros_like(brightness)] = 1.0
        return {"features": torch.ones(len(scenes), len(counts), 32, 32, 768), "cls": cls, "state": seen}

def load(path, device="cuda"):
    return Model()
"""


class Teacher:
    def __call__(self, images):
        out = types.SimpleNamespace()
        out.patches = torch.ones(len(images), G * G, D)
        cls = torch.zeros(len(images), D)
        cls[:, 1] = 1.0           # the teacher always says class 1
        out.cls = cls
        return out


def stand_ins(monkeypatch, tmp_path: Path) -> Path:
    images = tmp_path / "val"
    images.mkdir()
    samples = []
    for i, label in enumerate([0, 1, 2, 3, 1, 2]):
        path = images / f"ILSVRC2012_val_{i:08d}.JPEG"
        Image.fromarray(np.full((48, 80, 3), 60 * label + 20, dtype=np.uint8)).save(path, "PNG")
        samples.append((str(path), label))

    class Validation:
        def __init__(self):
            self.samples = samples

        def __len__(self):
            return len(samples)

        def __getitem__(self, index):
            return torch.zeros(3, 8, 8), samples[index][1]

    imagenet = types.ModuleType("canvit_pytorch.benchmarks.imagenet")
    imagenet.validation_set = lambda root, size_px: Validation()
    imagenet.CLASS_NAMES = [f"class {c}" for c in range(1000)]
    imagenet.NUM_VALIDATION_IMAGES = len(samples)
    benchmarks = types.ModuleType("canvit_pytorch.benchmarks")
    benchmarks.imagenet = imagenet
    hub = types.ModuleType("canvit_pytorch.hub")
    hub.repos = types.SimpleNamespace(DINOV3_VITB16_IN1K_PROBE="probe")
    preprocess = types.ModuleType("canvit_core.preprocess")
    preprocess.IMAGENET_MEAN, preprocess.IMAGENET_STD = (0.5, 0.5, 0.5), (0.25, 0.25, 0.25)
    hf = types.ModuleType("huggingface_hub")
    hf.hf_hub_download = lambda repo, name: "probe.safetensors"
    st = types.ModuleType("safetensors.torch")
    weight = torch.zeros(1000, D)
    weight[:CLASSES, :CLASSES] = torch.eye(CLASSES)
    st.load_file = lambda path: {"weight": weight, "bias": torch.zeros(1000)}
    for name, module in {"canvit_pytorch": types.ModuleType("canvit_pytorch"), "canvit_pytorch.benchmarks": benchmarks, "canvit_pytorch.benchmarks.imagenet": imagenet,
                         "canvit_pytorch.hub": hub, "canvit_core": types.ModuleType("canvit_core"), "canvit_core.preprocess": preprocess,
                         "huggingface_hub": hf, "safetensors": types.ModuleType("safetensors"), "safetensors.torch": st}.items():
        monkeypatch.setitem(sys.modules, name, module)
    return images


def test_a_handed_over_models_cls_is_scored_through_the_teacher_classifier(tmp_path, monkeypatch):
    from bench.job import classification
    from bench.job.adapter import Adapter

    root = stand_ins(monkeypatch, tmp_path)
    monkeypatch.setattr(classification, "PAGE_COUNT", 2)
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "fake_cls_entry.py").write_text(FAKE_MODEL)
    adapter = Adapter(tmp_path, {"scene_px": S, "output_grid": G, "entry": "fake_cls_entry"}, "cpu")
    out = tmp_path / "out"
    # one DataLoader worker process is enough here
    monkeypatch.setattr(torch.utils.data, "DataLoader", lambda *a, **k: torch.utils.data.dataloader.DataLoader(*a, **{**k, "num_workers": 0}))
    summaries = classification.run_model(adapter, root, out, [("C2F", 0), ("U-IID", 0)], None, Teacher(), "cpu", batch=4)
    assert all(s["cosine_curve"][0][0] == 1 and -1.0 <= s["cosine"] <= 1.0 for s in summaries)      # the output against DINOv3-B, every row
    assert all(s["mse_curve"][0][0] == 1 and s["mse"] >= 0.0 and s["mse_stats"]["seed"] == 777 for s in summaries)      # and its standardised MSE

    assert [s["policy"] for s in summaries] == ["C2F", "U-IID"]
    for summary in summaries:
        curve = dict(summary["curve"])
        assert curve[1] == pytest.approx(100 * 1 / 6, abs=0.01)     # first glimpse: class 0 for all, one image is class 0
        assert curve[2] == curve[21] == 100.0                        # from the second glimpse on, the true class
        assert summary["head"] == "teacher classifier" and summary["n_items"] == 6
    # two of six images are class 1; the teacher runs with the first row and every row reports it, as the released CanViT-B's job does
    assert summaries[0]["teacher_same_samples"] == summaries[1]["teacher_same_samples"] == pytest.approx(100 * 2 / 6, abs=0.01)
    saved = json.loads((out / "C2F_v0" / "result.json").read_text())
    assert saved["value"] == 100.0 and len(saved["page_scores"]) == 2
    page = np.load(next((out / "C2F_v0" / "page").glob("*.npz")))
    assert page["cls_cosine"].shape == (21,) and page["top5_ids"].shape == (21, 5) and page["feature_rgb"].shape[:3] == (21, G, G)
    assert len(list((out / "shared").glob("*.npz"))) == 2


def test_a_model_without_a_cls_stops_the_imagenet_job(tmp_path):
    from bench.job.adapter import Adapter

    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "fake_no_cls_entry.py").write_text(FAKE_MODEL.replace('"cls": cls, ', ""))
    adapter = Adapter(tmp_path, {"scene_px": S, "output_grid": G, "entry": "fake_no_cls_entry"}, "cpu")
    state = adapter.look(adapter.start(1), torch.zeros((1, 3, S, S), dtype=torch.uint8), np.array([[10, 20]]))
    with pytest.raises(SystemExit, match="no CLS"):
        adapter.read_cls(state)
