"""bench latency on the Jetson Nano, part 1 for CanViT models (look_kind window: the released CanViT-B, and models whose entry runs
canvit_pytorch): the look, the read, the scene's preparation and (for a record with a look_guide) the guided policy's probe as ONNX
graphs (opset 13) for TensorRT 8.2, with inputs and float32 reference outputs, in export.py's plan format.

A CanViT look computes the same tokens wherever it falls (its window is resampled to a fixed glimpse), so it is one engine. The graphs
follow the entry's run(): per look, the window's viewpoint, the glimpse resampled from the prepared scene, and the CanViT step; per
read, the canvas read out and de-standardised; once per run(), the scene prepared (scaled to 0..1, resized where the entry resizes,
standardised), which the RTX 5090's timing counts once a sequence of looks, so the Nano's per look adds it over the sequence's looks.
Replacements (the same values, each checked here): scaled_dot_product_attention -> plain products and softmax; apply_2d_rope -> cat;
the bilinear grid_sample of the window (opset 16) -> four gathers and their weights.
usage: python -m bench.nano.canvit --record model.json --folder <model folder> --out <dir>"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from .. import policies
from ..job.adapter import Adapter
from ..job.flops import COST_LOOKS, COST_SEQUENCES, cost_places, cost_policies
from .export import OPSET, adaptive_pool_mm, export_graph, frozen, ort_outputs, rope_cat, save_case, sdpa_math, stats



def gather_crop(spatial, centers, scales, size, grid_coords, viewpoint_type):
    """F.grid_sample(spatial, grid, bilinear, align_corners=False, zeros padding) at CanViT's viewpoint grid, as sample_at_viewpoint
    makes it, in gathers."""
    xy = grid_coords(viewpoint_type(centers=centers, scales=scales), size=size).flip(-1)
    B, C, H, W = spatial.shape
    x, y = xy[..., 0], xy[..., 1]
    ix, iy = ((x + 1) * W - 1) / 2, ((y + 1) * H - 1) / 2
    x0, y0 = torch.floor(ix), torch.floor(iy)
    wx1, wy1 = ix - x0, iy - y0
    flat = spatial.float().reshape(B, C, H * W)
    out = 0
    for xc, wx in ((x0, 1 - wx1), (x0 + 1, wx1)):
        for yc, wy in ((y0, 1 - wy1), (y0 + 1, wy1)):
            inside = ((xc >= 0) & (xc <= W - 1) & (yc >= 0) & (yc <= H - 1)).float()
            idx = (torch.minimum(torch.maximum(yc, torch.zeros_like(yc)), torch.full_like(yc, H - 1)) * W
                   + torch.minimum(torch.maximum(xc, torch.zeros_like(xc)), torch.full_like(xc, W - 1))).long().reshape(-1)
            out = out + flat[:, :, idx].reshape(B, C, *xy.shape[1:3]) * (wx * wy * inside)[:, None]
    return out.to(spatial.dtype)


class Parts:
    """The entry's per-run, per-look and per-read steps, for the two CanViT entries the benchmark holds: the released CanViT-B's
    (reference/canvit_b_released) and canvit_bench.py's (a CanViT we trained ourselves, with its own copy of canvit_pytorch)."""

    def __init__(self, entry):
        self.entry = entry
        self.bench = hasattr(entry, "viewpoint") and hasattr(entry, "raw")
        if self.bench:
            module = sys.modules[type(entry).__module__]
            self.sample = module.sample_at_viewpoint
            self.Viewpoint = module.Viewpoint
            self.glimpse_px = entry.glimpse_px
            self.step_net = lambda glimpse, state, vp: entry.net(glimpse=glimpse, state=state, viewpoint=vp).state
        else:
            from canvit_pytorch.viewpoint import Viewpoint, sample_at_viewpoint

            self.sample, self.Viewpoint = sample_at_viewpoint, Viewpoint
            self.glimpse_px = entry.repos.RELEASED_GLIMPSE_SIZE_PX
            self.step_net = lambda glimpse, state, vp: entry.net.canvit(glimpse=glimpse, state=state, viewpoint=vp).state
        self.viewpoint_module = sys.modules[self.sample.__module__]
        self.state_type = None

    def prepare(self, scenes):
        e = self.entry
        if self.bench:
            x = F.interpolate(scenes.float() / 255.0, size=(e.scene_px, e.scene_px), mode="area")
            return (x - e.im_mean) / e.im_std
        return (scenes.float() / 255 - e.mean) / e.std

    def viewpoint(self, looks, side):
        if self.bench:
            return self.entry.viewpoint(looks, side)
        centres = torch.stack([looks[:, 1] / (side / 2) - 1, looks[:, 0] / (side / 2) - 1], -1)
        return self.Viewpoint(centers=centres, scales=looks[:, 2])

    def crop(self, images, vp, exported: bool):
        if not exported:
            return self.sample(spatial=images, viewpoint=vp, glimpse_size_px=self.glimpse_px)
        return gather_crop(images, vp.centers, vp.scales, self.glimpse_px, self.viewpoint_module.viewpoint_grid_coords, self.Viewpoint)

    def read(self, canvas):
        e = self.entry
        if self.bench:
            pred = e.net.predict_teacher_patches(canvas)
            raw = e.net.teacher_patch_standardizer.destandardize(pred.float())
            return raw.view(raw.shape[0], e.grid, e.grid, -1)
        standard = e.net.predict_teacher_patches(canvas)
        return e.net.teacher_patch_standardizer.destandardize(standard.float()).float().view(canvas.shape[0], e.grid, e.grid, -1)


class Look(torch.nn.Module):
    def __init__(self, parts: Parts, side: int, state_type, exported: bool = True):
        super().__init__()
        self.parts, self.side, self.state_type, self.exported = parts, side, state_type, exported

    def forward(self, images, look, canvas, recurrent_cls):
        vp = self.parts.viewpoint(look, self.side)
        glimpse = self.parts.crop(images, vp, self.exported)
        state = self.parts.step_net(glimpse, self.state_type(canvas=canvas, recurrent_cls=recurrent_cls), vp)
        return state.canvas, state.recurrent_cls


class Read(torch.nn.Module):
    def __init__(self, parts: Parts):
        super().__init__()
        self.parts = parts

    def forward(self, canvas):
        return self.parts.read(canvas)


class Prepare(torch.nn.Module):
    def __init__(self, parts: Parts):
        super().__init__()
        self.parts = parts

    def forward(self, scene):
        return self.parts.prepare(scene)


class Probe(torch.nn.Module):
    """The guided policy's read of the canvas (policies.GUIDED): the look_guide probe's logits on the canvas cells and their entropy."""

    def __init__(self, adapter: Adapter):
        super().__init__()
        self.adapter = adapter

    def forward(self, cells):
        return policies.predictive_entropy(self.adapter.guide_logits(cells))


def patch_modules(prefixes) -> list:
    undo = [(F, "scaled_dot_product_attention", F.scaled_dot_product_attention), (F, "adaptive_avg_pool2d", F.adaptive_avg_pool2d)]
    F.scaled_dot_product_attention, F.adaptive_avg_pool2d = sdpa_math, adaptive_pool_mm
    for name, module in list(sys.modules.items()):
        if module is None or not any(p in name for p in prefixes):
            continue
        if getattr(module, "apply_2d_rope", None) is not None and callable(module.apply_2d_rope):
            undo.append((module, "apply_2d_rope", module.apply_2d_rope))
            module.apply_2d_rope = rope_cat
        if getattr(module, "scaled_dot_product_attention", None) is not None:
            undo.append((module, "scaled_dot_product_attention", module.scaled_dot_product_attention))
            module.scaled_dot_product_attention = sdpa_math
    return undo


@torch.no_grad()
def run(record: dict, folder: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    adapter = Adapter(folder, record, "cpu")
    torch.set_num_threads(16)
    entry = adapter.model
    if hasattr(entry, "amp"):
        entry.amp = False
    frozen(entry)
    parts = Parts(entry)
    side = adapter.scene_px
    gen = torch.Generator().manual_seed(0)
    scene_u8 = torch.randint(0, 256, (1, 3, side, side), dtype=torch.uint8, generator=gen)
    places = cost_places(adapter, "R-IID", 0)                       # (1, COST_LOOKS, 3) float: x, y, window side
    first = entry.run(scene_u8, places[:, :1], [1], state=None, return_canvas=False)
    state1 = first["state"]
    state_type = type(state1)
    look_in = places[0, 1:2].float()
    ref = entry.run(scene_u8, places[:, 1:2], [1], state=state1, return_canvas=False)
    images = parts.prepare(scene_u8)
    unchanged = Look(parts, side, state_type, exported=False)(images, look_in, state1.canvas, state1.recurrent_cls)
    look, read, prepare = Look(parts, side, state_type).eval(), Read(parts).eval(), Prepare(parts).eval()
    undo = patch_modules(["canvit_pytorch", "canvit_core", "canvit_5e13a99"])
    try:
        got = look(images, look_in, state1.canvas, state1.recurrent_cls)
        torch_check = {"next_canvas": stats(got[0].numpy(), ref["state"].canvas.float().numpy()), "next_recurrent_cls": stats(got[1].numpy(), ref["state"].recurrent_cls.float().numpy()),
                       "unchanged_steps_vs_run": stats(unchanged[0].numpy(), ref["state"].canvas.float().numpy())}
        crop_worst = 0.0
        for _ in range(50):         # the gather crop against grid_sample: viewpoints inside, across the border, outside
            vp = parts.Viewpoint(centers=torch.rand(1, 2, generator=gen) * 2.4 - 1.2, scales=torch.rand(1, generator=gen) * 0.95 + 0.05)
            crop_worst = max(crop_worst, float((parts.crop(images, vp, False) - parts.crop(images, vp, True)).abs().max()))
        ops = {"look": export_graph(look, (images, look_in, state1.canvas, state1.recurrent_cls), ["images", "look", "canvas", "recurrent_cls"],
                                    ["next_canvas", "next_recurrent_cls"], out / "look.onnx"),
               "read": export_graph(read, (ref["state"].canvas,), ["canvas"], ["features"], out / "read.onnx"),
               "prepare": export_graph(prepare, (scene_u8.to(torch.int32),), ["scene"], ["images"], out / "prepare.onnx")}
        guide = record.get("look_guide") or {}
        cells = None
        if guide.get("probe"):
            grid = adapter.grid
            cells = ref["state"].canvas[:, -grid * grid:].float().view(1, grid, grid, -1)
            adapter.guide_logits(cells)          # loads the probe before the trace
            frozen(adapter._guide_probe)
            ops["probe"] = export_graph(Probe(adapter).eval(), (cells,), ["cells"], ["entropy"], out / "probe.onnx")
    finally:
        for obj, name, value in reversed(undo):
            setattr(obj, name, value)
    accuracy = {"look_patched_torch_vs_run": torch_check, "crop_gathers_vs_grid_sample_max_abs": crop_worst}
    o = ort_outputs(out / "look.onnx", {"images": images, "look": look_in, "canvas": state1.canvas, "recurrent_cls": state1.recurrent_cls})
    accuracy["look_onnxruntime_vs_run"] = {"next_canvas": stats(o[0], ref["state"].canvas.float().numpy()), "next_recurrent_cls": stats(o[1], ref["state"].recurrent_cls.float().numpy())}
    o = ort_outputs(out / "read.onnx", {"canvas": ref["state"].canvas})
    accuracy["read_onnxruntime_vs_run"] = {"features": stats(o[0], ref["features"][:, 0].float().numpy())}
    o = ort_outputs(out / "prepare.onnx", {"scene": scene_u8.to(torch.int32)})
    accuracy["prepare_onnxruntime_vs_torch"] = stats(o[0], images.numpy())
    cases = out / "cases"
    cases.mkdir(exist_ok=True)
    save_case(cases, "look", {"images": images, "look": look_in, "canvas": state1.canvas, "recurrent_cls": state1.recurrent_cls},
              {"next_canvas": ref["state"].canvas.float(), "next_recurrent_cls": ref["state"].recurrent_cls.float()})
    save_case(cases, "read", {"canvas": ref["state"].canvas}, {"features": ref["features"][:, 0].float()})
    save_case(cases, "prepare", {"scene": scene_u8.to(torch.int32)}, {"images": images})
    fixed = [{"name": "look", "graph": "look.onnx", "case": "look"}, {"name": "prepare", "graph": "prepare.onnx", "case": "prepare"}]
    if cells is not None:
        entropy = Probe(adapter)(cells)
        o = ort_outputs(out / "probe.onnx", {"cells": cells})
        accuracy["probe_onnxruntime_vs_torch"] = stats(o[0], entropy.numpy())
        save_case(cases, "probe", {"cells": cells}, {"entropy": entropy})
        fixed.append({"name": "probe", "graph": "probe.onnx", "case": "probe"})
    plan = {"model_id": record["model_id"], "passes": 1, "tokens": adapter.tokens, "cut": "none: a CanViT look computes the same tokens wherever it falls",
            "policies": {p: [[0] * COST_LOOKS for _ in range(COST_SEQUENCES)] for p in cost_policies()}, "fixations": {}, "counts": [], "checked_counts": [],
            "fixed_engines": fixed, "guided": {"policy": guide["policy"], "base": "C2F"} if cells is not None else None,
            "scene_wh": [side, side], "look_graph": None, "read_graph": "read.onnx", "ops": ops, "accuracy": accuracy, "opset": OPSET}
    (out / "plan.json").write_text(json.dumps(plan, indent=1))
    print(f"nano export {record['model_id']}: CanViT look, read, preparation{', probe' if cells is not None else ''}; look vs run() rel rms "
          f"{accuracy['look_onnxruntime_vs_run']['next_canvas']['rel_rms']:.2e}, read {accuracy['read_onnxruntime_vs_run']['features']['rel_rms']:.2e}, "
          f"crop vs grid_sample {crop_worst:.2e}", flush=True)
    return plan


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--record", required=True)
    parser.add_argument("--folder", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--passes", type=int, default=None)
    args = parser.parse_args(argv)
    run(json.loads(Path(args.record).read_text()), Path(args.folder), Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
