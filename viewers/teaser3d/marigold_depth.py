"""Marigold's depth of a scene, kept for the viewer as a third reference beside DINOv3's full view and Depth Anything.

    CUDA_VISIBLE_DEVICES= python marigold_depth.py IMAGE_ID [--model every3_loop_720]
                            [--steps 4] [--ensemble 5] [--seed 0] [--device cpu] [--threads 24]

IMAGE_ID is the viewer's id of the image (the "img" of a saved state: "up:<hash>" for an upload, "davis:<clip>" or
"davis:<clip>@<frame>" for an example). The scene is cut from the image exactly as the viewer cuts it (the centre square;
server.scene_hires at twice the scene's side) and given to Marigold (prs-eth/marigold-depth-v1-1, OpenRAIL++ licence, through
diffusers' MarigoldDepthPipeline at its processing resolution of 768 px). The result is written to
marigold/<id>__<model>.npz, where server.py finds it:
  depth     (4G, 4G) float32   Marigold's depth, area-averaged to the grid of the viewer's depth maps
  depth_px  (S, S) float16     the same at the scene's side, for looking at
  meta      the settings and versions
Marigold's depth is affine-invariant DEPTH (0 near, 1 far; the true depth is a x depth + b with a and b unknown), while
the viewer's maps are disparity up to scale and shift. server.py turns the one into the other with a single number per
image (see marigold_target there).

Marigold is another model's prediction, not a measurement: a pseudo-label, as Depth Anything's map is.
On the CPU (24 threads of a Ryzen 9950X) a scene took about a minute and a half with 4 steps and an ensemble of 5.
The weights are read from marigold_depth_v1_1/ in the viewer's assets folder (server.asset: assets/ here, or the folder
TEASER3D_ASSETS names). diffusers and transformers come from the environment, or from the folder the setting MARIGOLD_PYLIB
names, which is put after the environment's packages.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
LIB = os.environ.get("MARIGOLD_PYLIB")               # a folder with diffusers and transformers (unset: the environment's own)
OUT = HERE / "marigold"


def file_of(img_id: str, mname: str) -> Path:
    return OUT / f"{re.sub(r'[^A-Za-z0-9_.@-]+', '_', img_id)}__{mname}.npz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("img")
    ap.add_argument("--model", default="every3_loop_720")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--ensemble", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=24)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    sys.path.insert(0, str(HERE))
    import server as SV                                     # the viewer's own way of cutting the scene from the image
    if LIB:
        sys.path.append(str(Path(LIB).expanduser()))        # after the environment's packages: its numpy, pillow and torch stay in use
    import diffusers
    from diffusers import MarigoldDepthPipeline

    fr = SV.model(a.model).frame
    S, G = fr.scene, fr.grid
    scene = Image.open(io.BytesIO(SV.scene_hires(a.img, a.model, 2))).convert("RGB")
    print(f"{a.img}: scene {S} px, given to Marigold at {scene.size[0]} px; {a.steps} steps, ensemble {a.ensemble}, {a.device}")
    pipe = MarigoldDepthPipeline.from_pretrained(str(SV.asset("marigold_depth_v1_1")), torch_dtype=torch.float32 if a.device == "cpu" else torch.float16).to(a.device)
    pipe.set_progress_bar_config(disable=True)
    t0 = time.time()
    out = pipe(scene, num_inference_steps=a.steps, ensemble_size=a.ensemble, processing_resolution=768, match_input_resolution=True,
               generator=torch.Generator(a.device).manual_seed(a.seed), output_type="pt")
    d = out.prediction.float().cpu()                         # (1, 1, H, W), 0 near .. 1 far
    d = d.reshape(1, 1, *d.shape[-2:])
    sec = time.time() - t0
    px = torch.nn.functional.interpolate(d, size=(S, S), mode="area")[0, 0]
    grid = torch.nn.functional.interpolate(d, size=(4 * G, 4 * G), mode="area")[0, 0]
    OUT.mkdir(exist_ok=True)
    f = file_of(a.img, a.model)
    np.savez_compressed(f, depth=grid.numpy().astype(np.float32), depth_px=px.numpy().astype(np.float16),
                        meta=json.dumps({"image": a.img, "model": a.model, "scene_px": S, "grid": 4 * G, "marigold": "prs-eth/marigold-depth-v1-1",
                                         "steps": a.steps, "ensemble": a.ensemble, "seed": a.seed, "processing_resolution": 768, "device": a.device,
                                         "diffusers": diffusers.__version__, "torch": torch.__version__, "seconds": round(sec, 1),
                                         "made": time.strftime("%Y-%m-%d %H:%M")}))
    print(f"wrote {f} in {sec:.0f} s: depth {tuple(grid.shape)}, range {float(grid.min()):.3f} to {float(grid.max()):.3f}")


if __name__ == "__main__":
    main()
