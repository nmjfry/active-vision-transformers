#!/usr/bin/env python3
"""Make the folder that hands a CanViT-B baseline run (train_canvit.py) to the benchmark (benchmark/SUBMISSION.md,
section 2, "You hand over the model"), in the layout of make_bench_folder.py's folders. From the run's checkpoint (last.pt or
best.pt) and the statistics the run used (its --stats), it writes

  <out>/model/checkpoint.pt    the model's weights (its patch standardiser among them), CanViT's configuration, the canvas
                               grid, the glimpse and scene sides, the run's statistics, its arguments and step (no optimiser)
  <out>/code/canvit_bench.py   the entry the benchmark calls: load(checkpoint, device) and model.run(scenes, fixations, counts,
                               state=None, return_canvas=True, standardised=False); a window model, looks (x, y, side)
  <out>/code/canvit_5e13a99/   CanViT (m2b3/CanViT at 5e13a99, MIT) as the run was trained with it, under a package name of
                               its own (see canvit_5e13a99/NOTICE)
  <out>/outputs/meta.json      the model record (SUBMISSION.md's fields), from the run's arguments, with gflops_per_look and
                               gflops_per_read counted here (torch.utils.flop_counter.FlopCounterMode, as the benchmark's flops
                               task counts them, on the GPU if there is one)
  <out>/README.md              what the folder holds, and which fields of meta.json are this script's reading

The entry computes what train_canvit.Runner computes (glimpse, then predict): see code/canvit_bench.py. Raw features are
the read-out destandardised with the model's own teacher_patch_standardizer (for a run started from DINOv3, the run's
statistics; for a run started from the released CanViT-B, the released model's own); standardised=True gives them
standardised with the run's statistics, Runner.predict's output. For a run started from DINOv3 the script checks that --stats
is the file the run's standardiser was set from.

The checkpoint is copied before it is read, so the last.pt of a run that is still training can be used. Last, a new Python
process loads the folder through code/canvit_bench.py as the benchmark does and checks the outputs (shapes, dtypes, device,
finite raw values, state= continuing a run, one look at a time as the benchmark's adapter calls it), then counts the FLOPs.

    python make_canvit_folder.py --ckpt RUN/last.pt --stats STATS.pt --out FOLDER [--description TEXT]
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
SRC = HERE                                           # canvit_bench.py and canvit_5e13a99/ are beside this script
VENDOR = "canvit_5e13a99"
IMPORT = re.compile(r"^(\s*)(from|import)(\s+)(canvit_core|canvit_pytorch)\b", re.M)
GLIMPSE_PX = 128                                     # train_canvit.GL: the glimpse side the CanViT runs are trained with
TEACHER_DIM = 768

CHECK = r'''
import importlib.util, json, sys, torch
spec = importlib.util.spec_from_file_location("canvit_bench", "code/canvit_bench.py")
e = importlib.util.module_from_spec(spec); sys.modules["canvit_bench"] = e; spec.loader.exec_module(e)
assert "canvit_pytorch" not in sys.modules and "canvit_core" not in sys.modules, "the entry imported an installed canvit"
dev = "cuda" if torch.cuda.is_available() else "cpu"
m = e.load("model/checkpoint.pt", device=dev)
S, G, R = m.scene_px, m.grid, m.registers
g = torch.Generator().manual_seed(7)
sc = torch.randint(0, 256, (2, 3, S, S), dtype=torch.uint8, generator=g)
fx = torch.cat([torch.randint(0, S, (2, 4, 2), generator=g).float(), 0.05 + 0.95 * torch.rand(2, 4, 1, generator=g)], -1)
o = m.run(sc, fx, [1, 2, 4], state=None, return_canvas=True)
f, c = o["features"], o["canvas"]
assert f.shape == (2, 3, G, G, 768) and f.dtype == torch.float32, (f.shape, f.dtype)
assert c.shape == (2, 3, R + G * G, m.net.canvit.canvas_dim) and c.dtype == torch.float32, (c.shape, c.dtype)
assert f.device.type == c.device.type == torch.device(dev).type, f.device
assert torch.isfinite(f).all() and torch.isfinite(c).all()
a = m.run(sc, fx[:, :2], [2], state=None, return_canvas=False)
b = m.run(sc, fx[:, 2:], [2], state=a["state"], return_canvas=False)
d_cont = float((b["features"][:, 0] - f[:, 2]).abs().max())
s = None
for k in range(4):                                   # as the benchmark's adapter calls it: one look a call, the state carried
    r = m.run(sc, fx[:, k:k + 1], [1], state=s, return_canvas=True)
    s = r["state"]
d_step = max(float((r["features"][:, 0] - f[:, 2]).abs().max()), float((r["canvas"][:, 0] - c[:, 2]).abs().max()))
p = m.run(sc, fx[:, :1], [1], state=None)
q = m.run(sc, fx[:, :1], [1], state=None)
d_first = float((p["features"] - f[:, :1]).abs().max())
d_rep = float((p["features"] - q["features"]).abs().max())
z = m.run(sc, fx, [4], state=None, return_canvas=False, standardised=True)["features"][:, 0]
d_std = float((z - ((f[:, 2].flatten(1, 2) - m.stats_mean) / m.stats_std).view_as(z)).abs().max())
rms = float(f.float().pow(2).mean().sqrt())
print(f"checked on {dev}: features {tuple(f.shape)}, canvas {tuple(c.shape)}, float32, raw values (RMS {rms:.2f}); continued "
      f"with state= against one run: largest difference {d_cont:.2g}; one look a call with the state carried: {d_step:.2g}; "
      f"first look alone against the longer run: {d_first:.2g}; the same call twice: {d_rep:.2g}; standardised=True against "
      f"the raw features standardised with the run's statistics: {d_std:.2g}")
assert d_rep == 0.0 and max(d_first, d_cont, d_step) <= 1e-3 * max(rms, 1.0) and d_std <= 1e-4, (d_rep, d_first, d_cont, d_step, d_std)
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode
totals = {}
for n in (1, 4):                                     # as benchmark/bench/job/flops.py: run() over 1 and 4 looks, one read each
    with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as mode:
        m.run(sc[:1], fx[:1, :n], [n], state=None, return_canvas=False)
    totals[n] = int(mode.get_total_flops())
look = (totals[4] - totals[1]) / 3
read = totals[1] - look
assert look > 0
params = sum(t.numel() for t in m.net.parameters())
print("FLOPS " + json.dumps({"gflops_per_look": round(look / 1e9, 3), "gflops_per_read": round(read / 1e9, 3), "params": params,
                              "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"}))
print("FOLDER LOADS AND RUNS AS THE BENCHMARK CALLS IT")
'''


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def copy_code(dst: Path):
    """The entry, and CanViT under its own package name: only the package names of the import lines change."""
    shutil.copy2(SRC / "canvit_bench.py", dst / "canvit_bench.py")
    root = SRC / VENDOR
    for p in sorted(root.rglob("*")):
        if "__pycache__" in p.parts or p.suffix == ".pyc" or ".bak" in p.name or p.is_dir():
            continue
        q = dst / VENDOR / p.relative_to(root)
        q.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix == ".py":
            text = IMPORT.sub(lambda m: f"{m[1]}{m[2]}{m[3]}{VENDOR}.{m[4]}", p.read_text())
            assert not re.search(r"^\s*(from|import)\s+canvit_(core|pytorch)\b", text, re.M), q
            q.write_text(text)
        else:
            shutil.copy2(p, q)
    (dst / VENDOR / "__init__.py").write_text(f'"""CanViT (m2b3/CanViT at 5e13a99, MIT): see NOTICE and LICENSE in this folder."""\n')


def stats_of(path, G2):
    """As train_canvit.load_stats: mean and std per position, float32, (G2, 768)."""
    st = torch.load(path, map_location="cpu")
    out = {k: (v.float() if v.dim() == 2 else v.float().expand(G2, -1)).contiguous() for k, v in st.items() if k in ("mean", "std")}
    if set(out) != {"mean", "std"} or out["mean"].shape != (G2, TEACHER_DIM):
        raise SystemExit(f"{path}: needs mean and std of {G2} positions x {TEACHER_DIM}; has "
                         f"{ {k: tuple(v.shape) for k, v in st.items() if torch.is_tensor(v)} }")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", required=True, help="a checkpoint of train_canvit.py (last.pt or best.pt)")
    ap.add_argument("--stats", required=True, help="the statistics the run used (its --stats)")
    ap.add_argument("--out", required=True, help="the folder to write (must not exist yet)")
    ap.add_argument("--description", default="")
    a = ap.parse_args()
    out = Path(a.out)
    assert not out.exists(), f"{out} exists: give a new folder"
    src = Path(a.ckpt)
    trained_at = datetime.datetime.fromtimestamp(src.stat().st_mtime, datetime.timezone.utc).isoformat(timespec="seconds")
    for d in ("model", "code", "outputs"):
        (out / d).mkdir(parents=True)
    tmp = out / "model" / "training_copy.pt"
    shutil.copy2(src, tmp)                                          # read a copy: the run may still be writing last.pt
    try:
        ck = torch.load(tmp, map_location="cpu", weights_only=False)
    except Exception as e:
        raise SystemExit(f"{src}: the copy does not load ({type(e).__name__}): the trainer was probably writing it; "
                         f"remove {out} and run again")
    tmp.unlink()                                                    # the folder's own copy, made above
    args = json.loads(json.dumps(ck.get("args") or {}, default=str))
    if "video_mix" not in args or "CanViT" not in str(args.get("recipe", "")) or args.get("init") not in ("dv3", "released"):
        raise SystemExit(f"{src}: not a checkpoint of train_canvit.py (its arguments have no video_mix, CanViT recipe "
                         "or --init dv3 / released)")
    grid, scene = int(args.get("canvas_grid") or 32), int(args.get("cvt_scene") or 512)
    if grid != 32 or scene != 512 or int(args.get("scene") or 1280) != scene:
        raise SystemExit(f"{src}: canvas {grid} x {grid}, CanViT's scene {scene} px, the run's scene {args.get('scene')} px; the "
                         "benchmark reads 32 x 32 features, and this script takes runs whose scene is the 512 px scene CanViT "
                         "sees (the 512 px crop frame)")
    sd = ck["model"]
    st = stats_of(a.stats, grid * grid)
    eps = 1e-6                                                      # PositionAwareStandardizer's
    own_mean, own_std = sd["teacher_patch_standardizer.mean"].float(), (sd["teacher_patch_standardizer.var"].float() + eps).sqrt()
    d_mean, d_std = float((own_mean - st["mean"]).abs().max()), float((own_std - st["std"]).abs().max())
    if args["init"] == "dv3" and max(d_mean, d_std) > 1e-4:         # train_canvit.build set it from the run's statistics
        raise SystemExit(f"{a.stats}: not the statistics this run used (the model's patch standardiser, set from them, differs "
                         f"by {d_mean:.3g} in mean and {d_std:.3g} in std)")
    copy_code(out / "code")
    sys.path.insert(0, str(out / "code"))
    from canvit_5e13a99.canvit_core.config import CanViTConfig
    from canvit_5e13a99.canvit_pytorch.model.pretraining import CanViTForPretraining
    cfg = dataclasses.asdict(CanViTConfig())                        # train_canvit.build: CanViTConfig() as it is
    net = CanViTForPretraining(canvit_config=CanViTConfig(**cfg), teacher_dim=TEACHER_DIM, teacher_patch_grid=grid)
    net.load_state_dict(sd)                                         # strict
    patch = net.canvit.patch_size
    registers, cdim = net.canvit.config.num_canvas_registers, net.canvit.canvas_dim
    del net
    sys.path.remove(str(out / "code"))
    step = int(ck.get("step") or 0)
    run = args.get("name") or src.parent.name
    inf = {"format": "canvit_bench 1", "model": sd, "canvit_config": cfg, "teacher_dim": TEACHER_DIM, "canvas_grid": grid,
           "glimpse_px": GLIMPSE_PX, "scene_px": scene, "stats": st, "run": run, "step": step, "args": args, "source": str(src),
           "trained_at": trained_at}
    torch.save(inf, out / "model" / "checkpoint.pt")
    del ck, inf
    try:
        commit = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True,
                                check=True).stdout.strip()
    except Exception:
        commit = (HERE / "COMMIT").read_text().strip() if (HERE / "COMMIT").exists() else "unknown"
    released = args["init"] == "released"
    warm, graded, stay = int(args.get("warm_max", 8)), int(args.get("glimpses", args.get("glances", 8))), float(args.get("p_stay", 0.3))
    mix, vw, vf = float(args.get("video_mix", 0.5)), int(args.get("vid_warm", 4)), int(args.get("vid_frames", 6))
    speeds, probs = args.get("vid_steps", args.get("vid_speeds", "0,1,2")), args.get("vid_p", "0.2,0.4,0.4")   # (older runs: glances, vid_speeds)
    crop = int(args.get("crop") or 0)
    start = ("the released weights (canvitb16-add-vpe-pretrain-g128px-s512px-in21k-dv3b16) fine-tuned" if released else
             "its backbone started from DINOv3 ViT-B/16 and the rest new, trained")
    meta = {
        "run": run, "step": step, "args": args,
        "description": a.description or (f"CanViT-B, {start} with aViT's schedule, fixations and loss on SA-V "
                                         f"({f'{crop} px crops' if crop else f'{scene} px scenes'}), {int(args.get('steps', 0)):,} steps, "
                                         f"batch {args.get('batch')}; step {step}"),
        "trained_at": trained_at, "checkpoint_sha256": sha256(out / "model" / "checkpoint.pt"), "code_commit": commit,
        "train_data": "SA-V: still frames and clips at 6 fps" + (f", {crop} px crops of each frame's 720 px square at native "
                      "resolution" if crop else "") + ("; started from the released CanViT-B (pretrained on ImageNet-21k with "
                      "DINOv3 ViT-B/16 as its teacher)" if released else "; the backbone started from DINOv3 ViT-B/16"),
        "train_seed": int(args.get("seed") or 0),
        "train_policies": (f"each glimpse centred on a uniform random place of the scene, its side drawn from CanViT's random_viewpoints "
                           f"distribution (a share s of the scene side on [0.05, 1], density proportional to 1 - s), the window moved "
                           f"inside the scene; still scenes: 0 to {warm} glimpses without loss, then {graded} with the loss, each after "
                           f"the first staying at the last place with probability {stay:g} (no returns, repeats or scene cuts); clips "
                           f"({mix:.0%} of the steps): 0 to {vw} frames without loss, then {vf} with the loss, one glimpse a frame, "
                           f"frames {speeds.replace(',', ', ')} apart at 6 fps with probabilities {probs.replace(',', ', ')} "
                           "(0: one frame repeated)"),
        "train_episode": {"kind": "glances", "warmup_max": warm, "graded": graded, "stay": stay, "return": 0.0, "repeat": 0.0,
                          "repeat_max": 0, "cut": 0.0, "policy": "U-IID"},
        "train_policy_names": ["U-IID"], "train_on_video": mix > 0,
        "scene_px": scene, "scene_filter": "PIL.BICUBIC",
        "look_kind": "window", "tokens_per_look": (GLIMPSE_PX // patch) ** 2, "output_grid": grid, "has_cls": False,
        "memory": "canvas", "has_canvas": True,
        "feature_space": f"DINOv3 ViT-B/16 raw patch features at {16 * grid} px",
        "canvas_layout": f"{registers} register cells, then {grid} x {grid} cells row-major ({cdim} channels)",
        "entry": "canvit_bench",
    }
    (out / "outputs" / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONDONTWRITEBYTECODE"] = "1"                            # no __pycache__ in the folder (SUBMISSION.md)
    r = subprocess.run([sys.executable, "-c", CHECK], cwd=out, env=env, capture_output=True, text=True)
    lines = r.stdout.strip().splitlines()
    print("\n".join(x for x in lines if not x.startswith("FLOPS ")))
    if r.returncode:
        raise SystemExit(f"the check of {out} failed:\n{r.stderr[-3000:]}")
    fl = json.loads(next(x for x in lines if x.startswith("FLOPS "))[6:])
    meta.update(gflops_per_look=fl["gflops_per_look"], gflops_per_read=fl["gflops_per_read"], params=fl["params"])
    (out / "outputs" / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    own = ("the released CanViT-B's own statistics, kept by the run (train_canvit.build); they differ from the run's "
           f"statistics by up to {d_mean:.3g} in mean and {d_std:.3g} in standard deviation" if released else
           f"the run's statistics, set by train_canvit.build (checked here: within {max(d_mean, d_std):.2g} of `{a.stats}`)")
    (out / "README.md").write_text(f"""# {run}, step {step}

CanViT-B, {start} with aViT's schedule, fixations and loss (`baselines/train_canvit.py`), handed to the benchmark as
SUBMISSION.md section 2 describes. Made by make_canvit_folder.py (github.com/nmjfry/active-vision-transformers, commit {commit}) from `{src}`
(written {trained_at}). `code/canvit_bench.py` is the entry: `load("model/checkpoint.pt", device)` and `run(scenes, fixations,
counts, state=None, return_canvas=True, standardised=False)`.

- `model/checkpoint.pt`: the model's weights (its patch standardiser among them), CanViT's configuration, the canvas grid
  ({grid} x {grid}), the glimpse ({GLIMPSE_PX} px) and scene ({scene} px) sides, the run's statistics (`{a.stats}`), its
  arguments and step. The optimiser state is left out.
- `code/canvit_bench.py`: the entry. `code/canvit_5e13a99/`: CanViT (m2b3/CanViT at commit 5e13a99, MIT, see its NOTICE and
  LICENSE), the code the run was trained with, with only the package names of its import lines changed, so the entry never uses or changes a `canvit_pytorch` installed in the environment.
- `outputs/meta.json`: the model record.

How the entry runs the model (as `train_canvit.Runner`, glimpse then predict):
- A look is a window (x, y, side): its centre in integer pixels of the {scene} px scene and its side as a share of the scene
  side, CanViT's viewpoint scale, as the released CanViT-B's wrapper (`benchmark/reference/canvit_b_released`) takes it. A
  window that reaches past the scene's edge (U-IID looks can) is moved inside the scene, its side kept, as the trainer
  placed every glimpse; a window inside the scene is not moved. The viewer draws the look as it
  was asked.
- Each window is resampled to a {GLIMPSE_PX} px glimpse ({meta['tokens_per_look']} tokens) of the ImageNet-normalised scene.
- `out["features"]`: the canvas read-out destandardised with the model's own patch standardiser: {own}. These are the raw
  DINOv3 features from which the trainer computed its loss. `standardised=True` gives them standardised with the
  run's statistics, as the loss saw them.
- `out["canvas"]`: {meta['canvas_layout']}. `out["state"]`: CanViT's state (canvas and recurrent CLS); passing it back
  continues the run. There is no `out["cls"]`: the CLS read-out was not trained by these runs (`has_cls` false).
- On CUDA the glimpse and the read-out run under bfloat16 autocast, as the model was trained and as the benchmark runs
  the released CanViT-B; `model.amp = False` gives float32.

Fields of meta.json that are this script's reading rather than read from the run:
- `train_data`: written from the run's arguments (`crop`, `init`).
- `train_policy_names` (`U-IID`) and the episode's `policy`: every glimpse centre is drawn uniformly over the scene
  (train_canvas.plan's draws); the side is drawn as R-IID draws it, and the window is moved inside the scene.
- `train_episode`: the still-scene episodes (train_canvas.plan without repeats, returns or cuts); clips are described in
  `train_policies`.
- `scene_filter` (`PIL.BICUBIC`): training cut its scenes from each frame's 720 px square without resizing them; frames whose
  short side was under 720 px were enlarged with a bicubic filter.
- `gflops_per_look` ({fl['gflops_per_look']}) and `gflops_per_read` ({fl['gflops_per_read']}): counted by this script
  through `run` over 1 and 4 looks, as the benchmark's flops task counts them (FlopCounterMode, attention on the plain-math
  backend), on {fl['device']}. `params` ({fl['params']:,}): every parameter of the loaded model, the untrained CLS read-out
  among them.
- `window_px` is not given: the window side changes from look to look, as for the released CanViT-B's record.
""")
    print(f"{out}: {run}, step {step}; {fl['gflops_per_look']} GFLOPs per look, {fl['gflops_per_read']} per read; "
          f"{sum(f.stat().st_size for f in out.rglob('*') if f.is_file()) / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
