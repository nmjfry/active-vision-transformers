"""FLOPs of the models the benchmark runs, for the FLOPs charts: per look and per read of each glimpse model, per forward pass of each
one-pass model. Counted by torch.utils.flop_counter.FlopCounterMode on CPU with attention forced to the plain-math backend, so every
product is counted. FLOPs here = 2 x multiply-adds (papers that count with fvcore or thop report multiply-adds).

  python measure_flops.py --out flops.json --model RECORD.json FOLDER [--model ...] [--canvit] [--dinov3 512x512 480x864 ...]
  python measure_flops.py --out pe.json --teacher pe_spatial_b16 512x512 256x256      # any teacher of bench/teachers.py, by its id

A teacher's one pass goes into flops.json's one_pass table as "<label> <size>" (bench/teachers.py label, the protocol's input size).

Heads (linear probes, label propagation) are not counted: they are the same for every row of a task."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def counted(fn):
    """Attention runs through PyTorch's plain-math backend, built of counted matrix products: the fused CPU kernel is not counted
    (0 FLOPs in torch 2.10), which would leave out every attention, the canvas reads and writes among them."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as mode:
        out = fn()
    return out, int(mode.get_total_flops())


@torch.no_grad()
def glimpse_model(record: dict, folder: str, looks: int = 4) -> dict:
    from bench import policies
    from bench.job.adapter import Adapter

    adapter = Adapter(Path(folder), record, "cpu")
    scene = torch.randint(0, 256, (1, 3, adapter.scene_px, adapter.scene_px), dtype=torch.uint8)
    places = adapter.places(policies.sequence("R-IID", looks, "flops", "scene", 0)[None])
    state, start = counted(lambda: adapter.start(1))
    per_look = []
    for g in range(looks):
        state, flops = counted(lambda: adapter.look(state, scene, places[:, g]))
        per_look.append(flops)
    _, read = counted(lambda: adapter.read(state))
    # A model whose run() returns its output with every look reads inside look(); its read() only returns that output.
    return {"model_id": record["model_id"], "scene_px": adapter.scene_px, "start": start, "per_look": per_look, "read": read,
            "read_in_look": bool(adapter.has_state)}


@torch.no_grad()
def canvit(grid: int, looks: int = 4) -> dict:
    """The released CanViT-B: a glimpse of 128 px and the canvas update, then the teacher-feature readout (counted apart)."""
    from canvit_pytorch.hub import repos
    from canvit_pytorch.model import CanViTForPretraining
    from canvit_pytorch.viewpoint import Viewpoint, sample_at_viewpoint

    net = CanViTForPretraining.from_pretrained(repos.FLAGSHIP).eval()
    image = torch.randn(1, 3, 512, 512)
    state = net.canvit.init_state(batch_size=1, canvas_grid_size=grid)
    per_look = []
    rng = np.random.default_rng(0)
    for _ in range(looks):
        viewpoint = Viewpoint(centers=torch.tensor(rng.uniform(-0.5, 0.5, (1, 2)), dtype=torch.float32), scales=torch.tensor([0.5]))
        glimpse = sample_at_viewpoint(spatial=image, viewpoint=viewpoint, glimpse_size_px=repos.RELEASED_GLIMPSE_SIZE_PX)
        out, flops = counted(lambda: net.canvit(glimpse=glimpse, state=state, viewpoint=viewpoint))
        state = out.state
        per_look.append(flops)
    _, read = counted(lambda: net.predict_teacher_patches(state.canvas))
    return {"model_id": f"canvit_b_released_c{grid}", "canvas": grid, "glimpse_px": repos.RELEASED_GLIMPSE_SIZE_PX, "per_look": per_look, "read": read, "read_in_look": False}


@torch.no_grad()
def dinov3(sizes: list[str]) -> dict:
    from canvit_pytorch.teacher import TEACHER_REPO, load_teacher

    teacher = load_teacher(TEACHER_REPO, torch.device("cpu"))
    found = {}
    for size in sizes:
        height, width = (int(v) for v in size.split("x"))
        _, flops = counted(lambda: teacher(torch.randn(1, 3, height, width)))
        found[size] = flops
    return found


@torch.no_grad()
def teacher_passes(teacher_id: str, sizes: list[str], weights: str | None = None) -> dict:
    """One pass of a teacher of bench/teachers.py at each protocol input size, as the jobs call it (bench/job/teacher.py: resized to its own
    side when its patch is not 16). weights: its released file, else random weights of the same architecture (FLOPs do not depend on them)."""
    from bench import teachers
    from bench.job import teacher as job_teacher

    import importlib

    spec = teachers.get(teacher_id)
    random = {"pe_spatial_b16": "PE", "dinov2_vitb14_reg": "DINOv2", "ibot_vitb16": "IBOT", "cradio_v3_b": "CRADIO"}    # their classes
    if spec.id in job_teacher.DINOV3:
        net = job_teacher.load(spec, "cpu")
    elif spec.id in random:
        module = importlib.import_module(f"bench.job.{job_teacher.NETS[spec.id]}")
        net = job_teacher.Wrapped(spec, module.load(weights) if weights else getattr(module, random[spec.id])().eval()).eval()
    else:
        raise SystemExit(f"no architecture for {teacher_id} here")
    found = {}
    for size in sizes:
        height, width = (int(v) for v in size.split("x"))
        _, flops = counted(lambda: net(torch.randn(1, 3, height, width)))
        found[f"{spec.label} {size}"] = flops
    return found


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", nargs=2, action="append", default=[], metavar=("RECORD", "FOLDER"))
    parser.add_argument("--canvit", action="store_true")
    parser.add_argument("--dinov3", nargs="*", default=[])
    parser.add_argument("--teacher", nargs="+", default=[], metavar=("ID", "SIZE"), help="a teacher of bench/teachers.py and its input sizes")
    parser.add_argument("--teacher-weights", default=None, help="the teacher's released weights (optional: FLOPs do not depend on them)")
    args = parser.parse_args(argv)
    torch.set_num_threads(16)
    found = {"counter": "torch.utils.flop_counter.FlopCounterMode on CPU", "unit": "FLOPs = 2 x multiply-adds", "glimpse_models": [], "dinov3_b": {}}
    for record_path, folder in args.model:
        found["glimpse_models"].append(glimpse_model(json.loads(Path(record_path).read_text()), folder))
        print(json.dumps(found["glimpse_models"][-1]), flush=True)
    if args.canvit:
        for grid in (32, 64):
            found["glimpse_models"].append(canvit(grid))
            print(json.dumps(found["glimpse_models"][-1]), flush=True)
    if args.dinov3:
        found["dinov3_b"] = dinov3(args.dinov3)
        print(json.dumps(found["dinov3_b"]), flush=True)
    if args.teacher:
        found["one_pass"] = teacher_passes(args.teacher[0], args.teacher[1:], args.teacher_weights)
        print(json.dumps(found["one_pass"]), flush=True)
    Path(args.out).write_text(json.dumps(found, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
