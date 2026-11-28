#!/usr/bin/env python3
"""Prepare a trained model for the benchmark by writing its submission folder (benchmark/SUBMISSION.md, section 2).

Given a training checkpoint (last.pt or best.pt) and the statistics file of its run, the script writes:

  <out>/model/checkpoint.pt   the inference file from export.py: the canvas model, the encoder, the arguments and step of
                              the run, and the standardisation statistics. avit.load reads it without any other file.
  <out>/code/avit_bench.py    the entry that the benchmark calls: load(checkpoint, device) and model.run(scenes, fixations,
                              counts, state=None, return_canvas=True, standardised=False)
  <out>/code/avit/            this package, which avit_bench.py imports
  <out>/outputs/meta.json     the model record (the fields in SUBMISSION.md), filled from the checkpoint arguments
  <out>/README.md             what the folder contains, and which fields of meta.json come from this script, not the run

    python make_bench_folder.py --ckpt RUN/last.pt --stats STATS.pt --out FOLDER [--passes N] [--zoom Z]
        [--frame crop512 | --average-to 32] [--description TEXT] [--backbone NAME]

The canvas. The benchmark reads 32 x 32 features per scene, so the model must give a 32 x 32 map. A run in the 512 px frame
(crop512) or the 1280 px frame already does. A run in the 720 px frame has a 45 x 45 canvas, so use one of these two options:
  --frame crop512    run the model on 512 px scenes with a 32 x 32 canvas (avit/inference.py). The RoPE positions are scaled
                     by 512 / 720, so a cell is still 16 px. --stats must then be the statistics of the crop512 frame.
  --average-to 32    run the model on its own 720 px scenes. The entry averages the 45 x 45 features and canvas cells to
                     32 x 32 by area. The registers and the carried state are not changed.

The checkpoint is copied before it is read, so you can use the last.pt of a run that is still training. If the copy was taken
while the trainer was writing the file, it fails to load. Run the script again to take a new copy.

The check. At the end, a new Python process loads the folder through code/avit_bench.py in the same way as the benchmark, on
the GPU if there is one. It checks the shapes and device of the outputs, and that the raw values are finite. It checks that
state= continues a run and gives the same result as one longer run. It checks that the first frame is the same whether or not
a state was passed before it.

Zoom. Use --zoom Z to run every look of the entry at zoom Z, the zoom factor of the paper (avit/fovea.py). The look then sees
the scene resized to floor(S Z) px. Z = 2 enlarges the scene 2 times, so the boxes are half their native side, and Z = 0.5
reduces it 2 times. Z is saved in model/checkpoint.pt ("zoom"), so avit.load and the entry run every look at Z without any
other change. The check confirms this. meta.json records Z in "zoom", in the description and in `run`, which is the name of
the run with _zoom<Z> added. The benchmark makes its model key from `run` and the step, so folders of one run at different
zooms are separate models there. fovea_px is the region of the 16 px boxes, scaled to scene px at Z.

Compute. The same process counts gflops_per_look and gflops_per_read for meta.json (at Z with --zoom). It uses the FLOP
counter of PyTorch (torch.utils.flop_counter.FlopCounterMode) with attention on the plain-math backend, as the flops task of
the benchmark does, on the GPU if there is one. The count goes through run() of the entry with one read. At each of 32 places
drawn uniformly over the scene, it counts one look and two looks at the same place. The cost of a look is the difference, and
the read is the rest. The encoder only runs on the tokens inside the scene, so a look costs more when more of its tokens are
inside, and the count depends on the places and the zoom. meta.json gives the mean number of tokens inside the scene. The
flops task of the benchmark counts run() over 1 and 4 looks at four places. Its read then also includes the difference between
the first look and the mean of the other three.

Other backbones (avit/backbones.py). A run with another backbone is prepared in the same way. Its features are D wide and in
the feature space of that model, which is named in feature_space in meta.json. The benchmark therefore needs the teacher
features of that backbone to score it (benchmark/bench/teachers.py). --stats must be for that backbone, and --backbone, if
given, must match the run.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from export import inference_file  # noqa: E402
from avit.backbones import check_same  # noqa: E402
from avit.canvas import fill_of  # noqa: E402
from avit.fovea import FRAMES, TOKEN, foveation_pattern, frame_of, zoom_side  # noqa: E402

ENTRY = '''"""The feature canvas behind the benchmark's model contract (benchmark/SUBMISSION.md, section 2). The
active-vision-transformers repository's make_bench_folder.py made this file.

load() reads model/checkpoint.pt (export.py's inference file) with this folder's copy of the avit package. run() is avit's
Model.run with the contract's names. state= is the canvas to continue from (None: the learned start canvas), and out["state"]
is the canvas after the last look. The outputs stay on the model's device.

Looks are fixations (x, y) in integer pixels of the scene. The features are D wide: 768 for DINOv3 ViT-B/16, and another
backbone's own width otherwise (self.model.backbone).

OUTPUT_GRID is the grid the benchmark reads. A model whose canvas is larger (45 x 45 in the 720 px frame) has its features
and canvas cells averaged to it, by area. The register cells and the carried state stay whole.

A folder made with --zoom has its zoom in model/checkpoint.pt ("zoom"). Model.run applies it to every look
(avit/inference.py), and self.model.zoom shows it (None: native).

Optional, and not part of the benchmark's contract. run(..., case=CASE, levels=None, seed=0) makes each look a token set of
avit/tokensets.py: several fixations, level sets, tilings, splits and merges. fixations is then (B, K, F, 2), and the first
fixation of each look is its reference point. run(..., boxes=[...]) takes explicit boxes (avit/inference.py). zoom= is
Model.run's zoom for such looks. Without these arguments, run() is the call the benchmark makes, unchanged."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import avit  # noqa: E402

OUTPUT_GRID = __OUTPUT_GRID__


def average(x, G):
    """Average cells to the benchmark's grid, by area: (B, C, G * G, D) or (B, C, G, G, D), row-major -> (B, C, OUTPUT_GRID,
    OUTPUT_GRID, D)."""
    B, C, D = x.shape[0], x.shape[1], x.shape[-1]
    y = x.reshape(B * C, G, G, D).permute(0, 3, 1, 2)
    return F.adaptive_avg_pool2d(y, OUTPUT_GRID).permute(0, 2, 3, 1).reshape(B, C, OUTPUT_GRID, OUTPUT_GRID, D)


class AViT:
    def __init__(self, checkpoint, device="cuda"):
        self.model = avit.load(str(checkpoint), device=str(device))
        self.device = str(device)
        G = self.model.frame.grid
        assert G >= OUTPUT_GRID, f"the benchmark reads {OUTPUT_GRID} x {OUTPUT_GRID} features; this model's canvas is {G} x {G}"

    def run(self, scenes, fixations, counts, state=None, return_canvas=True, standardised=False, **token_sets):
        """scenes: (B, 3, S, S) uint8. fixations: (B, K, 2), integer pixels (x, y). counts: the numbers of looks to read after.
        Returns features (B, len(counts), 32, 32, D), canvas (B, len(counts), cells, cdim) when return_canvas, and state.
        token_sets: the optional arguments case, levels, boxes, seed and zoom, passed to Model.run (module docstring)."""
        out = self.model.run(scenes, fixations, counts, canvas=state, return_canvas=return_canvas, standardised=standardised,
                             to_cpu=False, **token_sets)
        out["state"] = out.pop("last")
        out.pop("counts", None)
        G = self.model.frame.grid
        if G != OUTPUT_GRID:                             # averaged to the benchmark's grid (module docstring)
            with torch.no_grad():
                out["features"] = average(out["features"], G)
                if "canvas" in out:
                    c = out["canvas"]
                    R = c.shape[2] - G * G
                    cells = average(c[:, :, R:], G).flatten(2, 3)
                    out["canvas"] = torch.cat([c[:, :, :R], cells], 2)
        return out


def load(checkpoint, device="cuda"):
    return AViT(checkpoint, device)
'''

CHECK = r'''
import importlib.util, sys, torch
spec = importlib.util.spec_from_file_location("avit_bench", "code/avit_bench.py")
e = importlib.util.module_from_spec(spec); sys.modules["avit_bench"] = e; spec.loader.exec_module(e)
dev = "cuda" if torch.cuda.is_available() else "cpu"
m = e.load("model/checkpoint.pt", device=dev)
S = m.model.frame.scene
g = torch.Generator().manual_seed(7)
sc = torch.randint(0, 256, (2, 3, S, S), dtype=torch.uint8, generator=g)
fx = torch.randint(0, S, (2, 4, 2), generator=g)
o = m.run(sc, fx, [1, 2, 4], state=None, return_canvas=True)
f, c = o["features"], o["canvas"]
assert f.shape == (2, 3, 32, 32, m.model.m.c.tdim), f.shape
assert c.shape[:2] == (2, 3) and c.shape[-1] == m.model.m.c.cdim and c.shape[2] - 32 * 32 in (16, 17), c.shape
assert f.device.type == torch.device(dev).type, f.device
assert torch.isfinite(f).all() and torch.isfinite(c).all()
a = m.run(sc, fx[:, :2], [2], state=None, return_canvas=False)
b = m.run(sc, fx[:, 2:], [2], state=a["state"], return_canvas=False)
d_cont = float((b["features"][:, 0] - f[:, 2]).abs().max())
p = m.run(sc, fx[:, :1], [1], state=None)
q = m.run(sc, fx[:, :1], [1], state=None)
d_first = float((p["features"] - f[:, :1]).abs().max())
d_rep = float((p["features"] - q["features"]).abs().max())
rms = float(f.float().pow(2).mean().sqrt())
print(f"checked on {dev}: features {tuple(f.shape)}, canvas {tuple(c.shape)}, raw values (RMS {rms:.2f}); "
      f"continued with state= against one run: largest difference {d_cont:.2g}; first look alone against the longer run: "
      f"{d_first:.2g}; the same call twice: {d_rep:.2g}; zoom {m.model.zoom}")
assert d_rep == 0.0 and d_first <= 1e-3 * max(rms, 1.0) and d_cont <= 1e-2 * max(rms, 1.0), (d_rep, d_first, d_cont)
assert m.model.zoom == __ZOOM__, (m.model.zoom, __ZOOM__)
print("FOLDER LOADS AND RUNS AS THE BENCHMARK CALLS IT")
fx2 = torch.randint(0, S, (2, 2, 3, 2), generator=g)                  # the optional token-set call: tile64, 3 fixations a look
try:
    o2 = m.run(sc, fx2, [1, 2], case="tile64", return_canvas=False)
    assert o2["features"].shape == f[:, :2].shape and torch.isfinite(o2["features"]).all(), o2["features"].shape
    print("the optional token-set call (case tile64, 3 fixations a look) runs")
except AssertionError as e:           # positions tied to the pattern's slots (STT's learned positions): no token sets
    if "token sets: not with" not in str(e):
        raise
    print("the optional token-set call is not available for this model:", e)
import json
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode
def counted(fn):
    with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as mode:
        fn()
    return mode.get_total_flops()
side = m.model.sides(m.model.zoom, 1)[0]
fov = m.model.glimpser.fov
gq = torch.Generator().manual_seed(11)
look, read, inside = [], [], []
for i in range(32):
    s1 = torch.randint(0, 256, (1, 3, S, S), dtype=torch.uint8, generator=gq)
    p = torch.randint(0, S, (1, 1, 2), generator=gq)
    t1 = counted(lambda: m.run(s1, p, [1], state=None, return_canvas=False))
    t2 = counted(lambda: m.run(s1, p.repeat(1, 2, 1), [2], state=None, return_canvas=False))
    look.append(t2 - t1); read.append(2 * t1 - t2)
    inside.append(int(fov.valid(p[0].to(fov.corner.device), side).sum()))
mean = lambda x: sum(x) / len(x)
print("FLOPS " + json.dumps({"gflops_per_look": round(mean(look) / 1e9, 3), "gflops_per_read": round(max(mean(read), 0.0) / 1e9, 3),
                             "tokens_inside": round(mean(inside), 1), "device": dev,
                             "torch": torch.__version__}))
'''


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def get(args, *names, default=None):
    for n in names:
        if args.get(n) is not None:
            return args[n]
    return default


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", required=True, help="training checkpoint (last.pt or best.pt)")
    ap.add_argument("--stats", required=True, help="statistics file that the run used")
    ap.add_argument("--out", required=True, help="folder to write (must not exist yet)")
    ap.add_argument("--description", default="", help="description of the model in meta.json (default: written from the run)")
    ap.add_argument("--frame", choices=sorted(FRAMES), help="run the model in this frame instead of its own, "
                    "which must have the same cell size (crop512 for a run in the 720 px frame)")
    ap.add_argument("--passes", type=int, default=0, help="passes per look (default: as in the run). "
                    "A run trained with --loops 2 (1 to 3 passes) can use 2 or 3")
    ap.add_argument("--average-to", type=int, default=0, choices=[0, 32], help="32: run a model whose canvas is larger than "
                    "32 x 32 (the 720 px frame) on its own scenes, and average its features and canvas cells to 32 x 32")
    ap.add_argument("--backbone", default=None, help="backbone that the checkpoint must have (default: its own)")
    ap.add_argument("--zoom", type=float, default=None, help="run every look at this zoom, the paper's zoom factor (default: native). The "
                    "look sees the scene resized to floor(S x zoom) px, so 2 doubles it and 0.5 halves it (avit/fovea.py)")
    a = ap.parse_args()
    out = Path(a.out)
    assert not out.exists(), f"{out} exists: give a new folder"
    if a.zoom is not None and not 0.25 <= a.zoom <= 4:
        raise SystemExit(f"--zoom {a.zoom}: from 0.25 to 4 (training draws zooms from 0.5 to 2)")
    (out / "model").mkdir(parents=True)
    (out / "code").mkdir()
    (out / "outputs").mkdir()
    src = Path(a.ckpt)
    trained_at = datetime.datetime.fromtimestamp(src.stat().st_mtime, datetime.timezone.utc).isoformat(timespec="seconds")
    tmp = out / "model" / "training_copy.pt"
    shutil.copy2(src, tmp)                                          # read a copy, because the run may still be writing last.pt
    try:
        ck = torch.load(tmp, map_location="cpu", weights_only=False)
    except Exception as e:
        raise SystemExit(f"{src}: the copy does not load ({type(e).__name__}): the trainer was probably writing it; "
                         f"remove {out} and run again")
    args = ck.get("args") or {}
    bb = check_same(a.backbone, args, str(src))
    trained = frame_of(args)
    frame = FRAMES[a.frame] if a.frame else trained
    if a.average_to and (a.frame or frame.grid <= a.average_to):
        raise SystemExit(f"--average-to {a.average_to}: only for a run whose own canvas is larger than {a.average_to} x "
                         f"{a.average_to} (this run's is {frame.grid} x {frame.grid}), and not with --frame")
    if frame.grid != 32 and not a.average_to:
        raise SystemExit(f"{src}: its canvas is {frame.grid} x {frame.grid} (frame {frame.name}); the benchmark reads 32 x 32 "
                         "features: use a run in the 512 px crop frame (crop512) or the 1280 px frame, --average-to 32, or "
                         "--frame crop512 with statistics of the crop frame")
    og = a.average_to or frame.grid
    if frame != trained and frame.cell != trained.cell:
        raise SystemExit(f"--frame {frame.name}: its cells are {frame.cell} px, the run's {trained.cell} px")
    st = torch.load(a.stats, map_location="cpu")
    if st["mean"].shape[0] != frame.grid ** 2:
        raise SystemExit(f"{a.stats}: {st['mean'].shape[0]} positions; the {frame.name} frame needs {frame.grid ** 2} "
                         f"({frame.grid} x {frame.grid}): give that frame's statistics")
    inf = inference_file(ck, st, str(src), run_frame=frame.name if frame != trained else None)
    if a.passes:
        inf["passes"] = a.passes
    side = frame.scene
    if a.zoom is not None:                                          # every look at this zoom (module docstring)
        inf["zoom"] = a.zoom
        side = zoom_side(frame.scene, a.zoom)
    torch.save(inf, out / "model" / "checkpoint.pt")
    del ck
    tmp.unlink()                                                    # the copy in the folder, made above
    pkg = HERE / "avit"
    shutil.copytree(pkg, out / "code" / "avit", ignore=shutil.ignore_patterns("__pycache__", "*.bak*", "*.pyc"))
    (out / "code" / "avit_bench.py").write_text(ENTRY.replace("__OUTPUT_GRID__", str(og)))
    try:
        commit = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True,
                                check=True).stdout.strip()
    except Exception:
        commit = (HERE / "COMMIT").read_text().strip() if (HERE / "COMMIT").exists() else "unknown"
    corner, stride = foveation_pattern(fill=fill_of(args))
    fine = stride == 1                                             # the 16 px boxes
    fovea = int((corner[fine].max(0).values - corner[fine].min(0).values).max()) + TOKEN
    stay, ret, rep = float(get(args, "p_stay", default=0.3)), float(get(args, "p_return", default=0.2)), float(get(args, "p_rep", default=0.25))
    cut, rep_max = float(get(args, "p_cut", default=0.05)), int(get(args, "rep_max", default=7))
    warm, graded = int(get(args, "warm_max", default=8)), int(get(args, "glimpses", "glances", default=8))
    video = bool(args["video"]) if "video" in args else float(args.get("video_mix") or 0) > 0
    cls = bool(args.get("cls") or args.get("cls_out"))             # the CLS state, or the CLS read-out (--cls-out): out["cls"]
    run = args.get("name") or inf.get("run") or src.parent.name
    zs = f"{a.zoom:g}" if a.zoom is not None else None
    name = run + (f"_zoom{zs}" if zs else "")                       # one model per zoom in the benchmark (module docstring)
    regs = int(args.get("regs") or 16)
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"                            # no __pycache__ in the folder (SUBMISSION.md)
    r = subprocess.run([sys.executable, "-c", CHECK.replace("__ZOOM__", repr(a.zoom))], cwd=out, env=env, capture_output=True,
                       text=True)
    lines = r.stdout.strip().splitlines()
    print("\n".join(x for x in lines if not x.startswith("FLOPS ")))
    if r.returncode:
        raise SystemExit(f"the check of {out} failed:\n{r.stderr[-3000:]}")
    fl = json.loads(next(x for x in lines if x.startswith("FLOPS "))[len("FLOPS "):])
    fovea_z = round(fovea * frame.scene / side)                     # the region of the 16 px boxes in scene px at the zoom
    zoom_text = (f"every look at zoom {zs} (the scene resized to {side} px; {'enlarged' if side > frame.scene else 'reduced'} "
                 f"{max(side, frame.scene) / min(side, frame.scene):.3g} times)") if zs else ""
    meta = {
        "run": name, "step": int(inf["step"] or 0), "args": json.loads(json.dumps(args, default=str)), "zoom": a.zoom,
        "description": a.description or (f"aViT, {frame.name} frame ({frame.scene} px scene, {frame.grid} x {frame.grid} "
                                         f"canvas), {inf['passes']} pass{'es' if inf['passes'] != 1 else ''} a look, step {inf['step']}" + (
                                         f"; {zoom_text}" if zs else "") + (
                                         f"; trained in the {trained.name} frame ({trained.scene} px, {trained.grid} x "
                                         f"{trained.grid}), RoPE positions scaled by {frame.scene}/{trained.scene}"
                                         if frame != trained else "") + (
                                         f"; its {frame.grid} x {frame.grid} features and canvas cells averaged to {og} x {og}"
                                         if og != frame.grid else "")),
        "trained_at": trained_at, "checkpoint_sha256": sha256(out / "model" / "checkpoint.pt"), "code_commit": commit,
        "train_data": "SA-V: still frames and clips at 6 fps" + (f", {trained.crop} px crops of each frame's 720 px square at "
                      "native resolution" if trained.crop else f", the {trained.scene} px scene" if trained.scene != 1280 else ""),
        "train_seed": int(args.get("seed") or 0),
        "train_policies": f"uniform random places over the scene; stay {stay:g}, return {ret:g}, repeat {rep:g}; scene cut {cut:g}",
        "train_episode": {"kind": "glances", "warmup_max": warm, "graded": graded, "stay": stay, "return": ret, "repeat": rep,
                          "repeat_max": rep_max, "cut": cut, "policy": "U-IID"},
        "train_policy_names": ["U-IID"], "train_on_video": video,
        "scene_px": frame.scene, "scene_filter": "PIL.BICUBIC",
        "look_kind": "fixation", "tokens_per_look": int(stride.numel()), "output_grid": og, "has_cls": cls,
        "fovea_px": fovea_z, "memory": "canvas", "has_canvas": True,
        "gflops_per_look": fl["gflops_per_look"], "gflops_per_read": fl["gflops_per_read"],
        "gflops_counted": (f"PyTorch's FLOP counter with math attention on {fl['device']} (torch {fl['torch']}), through the "
                           f"entry's run() with one read: one look and two looks at the same place, at 32 places drawn uniformly "
                           f"over the scene{', at zoom ' + zs if zs else ''}; {fl['tokens_inside']} of {int(stride.numel())} "
                           f"tokens inside the scene a look on average"),
        "backbone": bb.name,
        "teacher": bb.name,                               # the benchmark's teacher (benchmark/bench/teachers.py, same names).
                                                          # Without it the benchmark scores the model against DINOv3 ViT-B/16.
        "feature_space": f"{bb.label} raw patch features ({bb.width} wide) at {bb.patch * frame.grid} px" + (
                         f", averaged to {og} x {og}" if og != frame.grid else ""),
        "canvas_layout": ("the CLS state, then " if args.get("cls") else "") + ("(the carried state has two more rows at the end, the CLS read-out's memory) " if args.get("cls_acc") else "") + f"{regs} register cells, then {frame.grid} x {frame.grid} cells "
                         + (f"averaged to {og} x {og}, " if og != frame.grid else "") + "row-major",
        "entry": "avit_bench",
    }
    (out / "outputs" / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    (out / "README.md").write_text(f"""# {name}, step {meta['step']}

An aViT model (github.com/nmjfry/active-vision-transformers, commit {commit}), handed to the benchmark as SUBMISSION.md
section 2 describes. `code/avit_bench.py` is the entry. It gives `load("model/checkpoint.pt", device)` and `run(scenes,
fixations, counts, state=None, return_canvas=True, standardised=False)`. make_bench_folder.py made the folder from `{src}`
(written {trained_at}).

- `model/checkpoint.pt`: export.py's inference file (canvas model, encoder, arguments, step, standardisation statistics).
- `code/avit/`: the package. `code/avit_bench.py`: the entry.
- `outputs/meta.json`: the model record. The scene is {frame.scene} px and the canvas {frame.grid} x {frame.grid} cells of 16 px
  (features of {bb.label}, {bb.width} wide, at {bb.patch * frame.grid} px). The model takes {meta['tokens_per_look']} tokens a look and {inf['passes']} pass{'es' if inf['passes'] != 1 else ''} a look, and has {'a CLS output (out["cls"])' if cls else 'no CLS output'}.
- Compute: {fl['gflops_per_look']} GFLOPs a look and {fl['gflops_per_read']} a read (`gflops_per_look`, `gflops_per_read`).
  `gflops_counted` says how they were counted. On average {fl['tokens_inside']} of {meta['tokens_per_look']} tokens are inside the
  scene a look, and the encoder runs on those only.

Optional, outside the benchmark's contract: `run(..., case="tile64")` makes each look a multi-fixation token set, with
fixations (B, K, F, 2). The other cases of avit/tokensets.py are given the same way. `boxes=` takes explicit boxes
(avit/inference.py). The benchmark's own call uses none of these.

Fields of meta.json that are this script's reading, not read from the run:
- `train_data`: written from the frame. The run's data folder is not in its arguments.
- `train_policy_names` (`U-IID`) and the episode's `policy`: training draws each fixation uniformly over the scene.
- `scene_filter` (`PIL.BICUBIC`): training never resized SA-V's frames in this frame. The package enlarges with a bicubic
  filter and reduces with a box filter.
- `fovea_px` ({fovea_z}): the side of the region covered by the 16 px boxes{', at this zoom' if zs else ''}.
""" + (f"""
Zoom: {zoom_text}. The look's pattern is laid out in the resized scene, which is enlarged with a bicubic filter or reduced
by area averages. Each token's box therefore covers {frame.scene / side:.3g} times its native side of the scene, and the 16 px
boxes cover {16 * frame.scene / side:.3g} px. Fixations stay in px of the {frame.scene} px scene. The zoom is in
`model/checkpoint.pt` ("zoom"), and avit's Model.run applies it to every look (avit/inference.py). `run` in meta.json is the
run's name with `_zoom{zs}` added, so the folders of this run at other zooms are separate models in the benchmark.
`args["name"]` keeps the run's own name, and `zoom` in meta.json is {zs}.
""" if zs else "") + (f"""
The run was trained in the {trained.name} frame ({trained.scene} px scenes, {trained.grid} x {trained.grid} canvas). It runs
here in the {frame.name} frame ({frame.scene} px scenes, {frame.grid} x {frame.grid} canvas). The canvas attention's RoPE
positions are scaled by {frame.scene}/{trained.scene}, so a cell keeps the 16 px spacing it was trained with. The read-out uses
the {frame.name} frame's statistics (`{a.stats}`). See avit/inference.py.
""" if frame != trained else "") + (f"""
The run's canvas is {frame.grid} x {frame.grid} cells of 16 px on {frame.scene} px scenes. The benchmark reads {og} x {og}, so
`code/avit_bench.py` averages the features and the canvas cells to {og} x {og}, by area (OUTPUT_GRID in the entry). The 16
register cells come first in `out["canvas"]`, unchanged. `out["state"]` keeps the whole {frame.grid} x {frame.grid} canvas, so a
video continues from the model's own canvas.
""" if og != frame.grid else ""))
    print(f"{out}: {name}, step {meta['step']}; {fl['gflops_per_look']} GFLOPs a look, {fl['gflops_per_read']} a read "
          f"({fl['tokens_inside']} tokens inside the scene a look, on {fl['device']}); "
          f"{sum(f.stat().st_size for f in out.rglob('*') if f.is_file()) / 1e9:.2f} GB")

if __name__ == "__main__":
    main()
