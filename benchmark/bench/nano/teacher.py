"""bench latency --device nano --baselines: each teacher's one forward (DINOv3-B, PE-Spatial-B, DINOv2-B) at the sizes the baseline rows name
(flops.json one_pass), and the box
policies' detector forward (the tracker boxes' YOLO11n at its input size, as tools/track_boxes.py times it on the RTX 5090), timed
on the Jetson Nano as float32 TensorRT engines, into results/latency_baselines_nano.json. The rows in NOT_ON_NANO (the DAVIS
whole-frame sizes, and the ADE20K whole images at 512 px) are not timed there: their inputs do not fit in its memory as one engine,
and they stay out of the Nano's latency graph. A row
averaged over images of many sizes (ADE whole) takes the mean of its sizes' times, weighted by their images,
if every size it needs was timed (job/latency.py teacher_inputs, from bench/items/ade_val_sizes.json).

Export (on this machine's CPU, in nano_export_python): python -m bench.nano.teacher --out <dir> --sizes DINOv3-B=512x512,PE-Spatial-B=512x512 [--detector W]"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch

from .export import OPSET, export_graph, frozen, ort_outputs, save_case, sdpa_math, stats

SIZE = re.compile(r"^DINOv3-B (\d+)x(\d+)$")
NOT_ON_NANO = {"DINOv3-B 480x864": "a DAVIS whole-frame size: it does not fit in the Nano's memory as one engine",
               "DINOv3-B 512x912": "a DAVIS whole-frame size: it does not fit in the Nano's memory as one engine",
               "DINOv3-B 960x1712": "a DAVIS whole-frame size: it does not fit in the Nano's memory as one engine",
               "DINOv3-B ADE whole 512": "its images' inputs reach 2,496 tokens, past what fits in the Nano's memory as one engine"}


class Forward(torch.nn.Module):
    def __init__(self, teacher):
        super().__init__()
        self.teacher = teacher

    def forward(self, image):
        out = self.teacher(image)
        return out.patches, out.cls


def rope_pairs(xy, head_dim=64, theta=10000.0):
    """bench/job/pe_spatial.rope with each frequency doubled onto its pair of dimensions by stack and flatten (repeat_interleave(2, -1))."""
    n = head_dim // 4
    inv = 1.0 / theta ** (torch.arange(0, 2 * n, 2, dtype=torch.float32, device=xy.device) / (2 * n))
    parts = []
    for a in (0, 1):
        f = xy[:, a, None].float() * inv
        parts.append(torch.stack([f, f], -1).flatten(-2))
    ang = torch.cat(parts, -1)
    return torch.cos(ang), torch.sin(ang)


GRAPH = {"DINOv3-B": "dinov3b", "PE-Spatial-B": "pe_spatial_b", "DINOv2-B": "dinov2_b"}      # a teacher's graphs and cases, by label


def graph_name(label: str, h: int, w: int) -> str:
    return f"{GRAPH[label]}_{h}x{w}"


@torch.no_grad()
def export_teacher(out: Path, label: str, sizes: list[tuple[int, int]]) -> dict:
    """One forward of the teacher of label at each size, as the jobs call it (bench/job/teacher.py; job/latency.py load_teacher_for):
    a teacher whose patch is not 16 sees the scene resized to its own side inside the graph."""
    import torch.nn.functional as F

    from ..job.latency import load_teacher_for
    from .export import adaptive_pool_mm, grid_sample_gathers

    teacher = load_teacher_for(label, "cpu").eval()
    frozen(teacher)
    found = {}
    cases = out / "cases"
    cases.mkdir(parents=True, exist_ok=True)
    for h, w in sizes:
        name = graph_name(label, h, w)
        if (out / f"{name}.json").exists():
            found[name] = json.loads((out / f"{name}.json").read_text())
            continue
        image = torch.randn(1, 3, h, w, generator=torch.Generator().manual_seed(0))
        ref = Forward(teacher)(image)
        plain = (F.scaled_dot_product_attention, F.adaptive_avg_pool2d, F.grid_sample, F.interpolate)
        interpolate = F.interpolate

        def interpolate_area(x, size=None, scale_factor=None, mode="nearest", *args, **kwargs):      # area resizing as its products
            return adaptive_pool_mm(x, size) if mode == "area" else interpolate(x, size, scale_factor, mode, *args, **kwargs)
        F.scaled_dot_product_attention, F.adaptive_avg_pool2d, F.grid_sample, F.interpolate = sdpa_math, adaptive_pool_mm, grid_sample_gathers, interpolate_area
        from ..job import pe_spatial

        rope = pe_spatial.rope
        pe_spatial.rope = rope_pairs      # repeat_interleave exports with mismatched ranks at opset 13: the same tables by stack
        net = getattr(teacher, "net", None)
        pos_grid = type(net).pos_grid if hasattr(type(net), "pos_grid") else None
        if pos_grid is not None:          # a table resized to the input's grid (DINOv2: antialiased bicubic, no opset 13 form): the input
            fixed = {}                     # size is fixed, so the resized table is a constant, computed before the trace

            def constant_grid(self, h, w):
                h, w = int(h), int(w)      # in the trace the grid's sides are traced sizes: as numbers they are the same input's
                if (h, w) not in fixed:
                    fixed[h, w] = pos_grid(self, h, w).detach()
                return fixed[h, w]
            type(net).pos_grid = constant_grid
            with torch.no_grad():
                Forward(teacher)(image)        # fills the table for the input's grid outside the trace
        try:
            export_graph(Forward(teacher).eval(), (image,), ["image"], ["patches", "cls"], out / f"{name}.onnx")
        finally:
            F.scaled_dot_product_attention, F.adaptive_avg_pool2d, F.grid_sample, F.interpolate = plain
            pe_spatial.rope = rope
            if pos_grid is not None:
                type(net).pos_grid = pos_grid
        o = ort_outputs(out / f"{name}.onnx", {"image": image})
        save_case(cases, name, {"image": image}, {"patches": ref[0], "cls": ref[1]})
        found[name] = {"graph": f"{name}.onnx", "case": name, "onnxruntime_vs_torch": {"patches": stats(o[0], ref[0].numpy()), "cls": stats(o[1][None], ref[1].numpy()[None])}}
        (out / f"{name}.json").write_text(json.dumps(found[name], indent=1))
        print(f"{name}: exported, onnxruntime vs torch {found[name]['onnxruntime_vs_torch']['patches']['rel_rms']:.2e}", flush=True)
    return found


@torch.no_grad()
def export_detector(out: Path, weights: str, imgsz: int) -> dict:
    """The detector's network forward on a square frame at imgsz (the module tools/track_boxes.py's tracker_cost times), float32."""
    from ultralytics import YOLO

    net = YOLO(weights).model.float().eval()
    frozen(net)

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = net

        def forward(self, x):
            y = self.net(x)
            return y[0] if isinstance(y, (list, tuple)) else y

    x = torch.rand(1, 3, imgsz, imgsz, generator=torch.Generator().manual_seed(0))
    ref = Net()(x)
    export_graph(Net().eval(), (x,), ["image"], ["detections"], out / "detector.onnx")
    o = ort_outputs(out / "detector.onnx", {"image": x})
    cases = out / "cases"
    cases.mkdir(parents=True, exist_ok=True)
    save_case(cases, "detector", {"image": x}, {"detections": ref})
    found = {"graph": "detector.onnx", "case": "detector", "imgsz": imgsz, "weights": weights, "onnxruntime_vs_torch": stats(o[0], ref.numpy())}
    (out / "detector.json").write_text(json.dumps(found, indent=1))
    return found


def measure(nano, device: dict) -> None:
    """Exports what is missing, times each engine on the Nano, writes results/latency_baselines_nano.json."""
    import os
    import subprocess

    from .. import config
    from ..job.flops import tracker_data
    from . import run

    work = config.work_dir() / "nano" / "baselines"
    work.mkdir(parents=True, exist_ok=True)
    from ..job.latency import teacher_inputs

    one_pass = json.loads((config.CODE_ROOT / "flops.json").read_text())["one_pass"]
    from ..job.latency import teacher_label

    inputs = {n: teacher_inputs(n) for n in one_pass if teacher_label(n) and n not in NOT_ON_NANO}
    inputs = {n: v for n, v in inputs.items() if v}
    sizes = {(teacher_label(n), h, w) for n, v in inputs.items() for h, w in v}
    boxes = tracker_data()
    command = [str(Path(config.NANO_EXPORT_PYTHON) / "python"), "-m", "bench.nano.teacher", "--out", str(work), "--sizes", ",".join(f"{label}={h}x{w}" for label, h, w in sorted(sizes))]
    if boxes is not None:          # the tracker boxes' detector weights, beside the work folder, checked against the box file
        import hashlib

        weights = work / boxes["detector"]
        if not weights.exists() or hashlib.sha256(weights.read_bytes()).hexdigest() != boxes.get("weights_sha256"):
            raise SystemExit(f"put the tracker boxes' detector {boxes['detector']} (sha256 {boxes.get('weights_sha256')}) at {weights}")
        command += ["--detector", str(weights), "--imgsz", str(boxes["imgsz"])]
    environment = {**os.environ, "PYTHONPATH": str(config.CODE_ROOT), "HF_HUB_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": ""}
    with open(work / "export.log", "a") as log:
        if subprocess.run(command, env=environment, cwd=config.CODE_ROOT, stdout=log, stderr=subprocess.STDOUT).returncode != 0:
            raise SystemExit(f"the Nano export of the baselines failed: see {work / 'export.log'}")
    progress_file = work / "progress.json"
    progress = json.loads(progress_file.read_text()) if progress_file.exists() else {}
    folder = f"{run.REMOTE}/baselines"
    nano.sh(f"mkdir -p ~/{folder}/engines ~/{folder}/cases")
    specs = [json.loads((work / f"{graph_name(label, h, w)}.json").read_text()) for label, h, w in sorted(sizes)]
    if (work / "detector.json").exists():
        specs.append(json.loads((work / "detector.json").read_text()))
    for spec in specs:
        key = spec["case"]
        if key in progress:
            continue
        nano.put([work / spec["graph"]], f"{folder}/")
        nano.put(sorted((work / "cases").glob(f"{key}.*")), f"{folder}/cases/")
        engine = f"engines/{key}.plan"
        try:
            built = run.build_once(nano, folder, f"python3 ../build_engine.py {spec['graph']} {engine} {{build}}", engine, key)
        except RuntimeError as error:
            progress[key] = {"not_timed": f"the engine does not build on the Nano ({str(error).splitlines()[0]})"}
        else:
            progress[key] = {"time": run.timed(nano, folder, engine, key), "accuracy": run.compared(nano, folder, engine, key, work / "cases", work), "built_with": built}
        nano.sh(f"rm -f ~/{folder}/{engine} ~/{folder}/{spec['graph']}")
        progress_file.write_text(json.dumps(progress, indent=1))
        print(f"  baselines: {key} {progress[key].get('time', {}).get('median_ms', progress[key].get('not_timed'))}", flush=True)
    ms = {key: v["time"]["median_ms"] for key, v in progress.items() if "time" in v}
    found, missing = {}, {}
    for n, weights in inputs.items():
        keys = [(graph_name(teacher_label(n), h, w), c) for (h, w), c in weights.items()]
        if all(k in ms for k, _ in keys):
            found[n] = round(sum(ms[k] * c for k, c in keys) / sum(c for _, c in keys), 4)
        else:
            missing[n] = "; ".join(sorted({progress.get(k, {}).get("not_timed", "not timed") for k, _ in keys if k not in ms}))
    for n, why in NOT_ON_NANO.items():
        if n in one_pass:
            missing[n] = why + ", so it is not timed there"
    result = {"one_pass": found, "not_timed": missing, "device": f"Jetson Nano ({device['l4t']}, TensorRT {device['tensorrt']}), MAXN, jetson_clocks", "batch": 1,
              "method": "TensorRT float32 engine timed with trtexec: GPU compute time of one forward at batch 1, a replayed CUDA graph, median of at least 50 calls after 2 s of warm-up",
              "accuracy": {k: v.get("accuracy") for k, v in progress.items()},
              "engines_built_with_cudnn": sorted(k for k, v in progress.items() if v.get("built_with") == run.BUILD_WITH_CUDNN),
              "engines_built_with_768_mb": sorted(k for k, v in progress.items() if v.get("built_with") == run.BUILD_WIDE)}
    if "detector" in ms:
        result["tracker_ms_per_frame"] = round(ms["detector"], 4)
        result["tracker"] = {"detector": boxes["detector"], "imgsz": boxes["imgsz"], "what": "the detector's network forward on a square frame, as tools/track_boxes.py times it"}
    out = config.results_dir() / "latency_baselines_nano.json"
    out.write_text(json.dumps(result, indent=1))
    print(f"baseline latency on the Nano: {found}; not timed: {sorted(missing)}", flush=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--sizes", default="")
    parser.add_argument("--detector", default="")
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(16)
    by_teacher: dict[str, list] = {}
    for item in (v for v in args.sizes.split(",") if v):      # "<label>=<h>x<w>", or "<h>x<w>" for DINOv3-B
        label, size = item.split("=") if "=" in item else ("DINOv3-B", item)
        by_teacher.setdefault(label, []).append(tuple(int(v) for v in size.split("x")))
    for label, sizes in by_teacher.items():
        export_teacher(out, label, sizes)
    if args.detector and not (out / "detector.json").exists():
        export_detector(out, args.detector, args.imgsz)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
