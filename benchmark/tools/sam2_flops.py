"""FLOPs per frame of SAM 2.1-t and -b+ as they track a DAVIS video (tools/square_davis.py data): the first frame with its mask, then each
following frame (image encoder, memory attention, mask decoder, memory encoder). Counted by torch.utils.flop_counter on CPU with
attention forced to the plain-math backend; FLOPs = 2 x multiply-adds. Run in SAM 2's container (foveated_canvit fair_sam2.sbatch).

  python sam2_flops.py DATA OUT.json [--video bike-packing] [--frames 6]"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
from PIL import Image
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

CONFIGS = {"t": ("configs/sam2.1/sam2.1_hiera_t.yaml", "sam2.1_hiera_tiny.pt"), "b+": ("configs/sam2.1/sam2.1_hiera_b+.yaml", "sam2.1_hiera_base_plus.pt")}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data")
    parser.add_argument("out")
    parser.add_argument("--video", default="bike-packing")
    parser.add_argument("--frames", type=int, default=6)
    args = parser.parse_args()
    from sam2.build_sam import build_sam2_video_predictor

    data = Path(args.data)
    frames = sorted((data / "JPEGImages/480p" / args.video).glob("*.jpg"))[: args.frames]
    work = Path(tempfile.mkdtemp())
    for path in frames:
        shutil.copy(path, work / path.name)
    mask = np.array(Image.open(sorted((data / "Annotations/480p" / args.video).glob("*.png"))[0]))
    found = {"counter": "torch.utils.flop_counter.FlopCounterMode on CPU, math attention", "unit": "FLOPs = 2 x multiply-adds", "video": args.video,
             "frame_px": list(Image.open(frames[0]).size), "objects": int(len([v for v in np.unique(mask) if v])), "models": {}}
    for name, (config, weights) in CONFIGS.items():
        predictor = build_sam2_video_predictor(config, str(Path(os.environ["SAM2_WEIGHTS"]) / weights), device="cpu", apply_postprocessing=False,
                                               hydra_overrides_extra=["++model.non_overlap_masks=true"])
        with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
            state = predictor.init_state(str(work))
            with FlopCounterMode(display=False) as first:
                for object_id in (int(v) for v in np.unique(mask) if v):
                    predictor.add_new_mask(inference_state=state, frame_idx=0, obj_id=object_id, mask=mask == object_id)
            per_frame = []
            with FlopCounterMode(display=False) as total:
                for _ in predictor.propagate_in_video(state):
                    per_frame.append(int(total.get_total_flops()))
        steps = np.diff([0, *per_frame]).tolist()
        found["models"][name] = {"first_frame_prompt": int(first.get_total_flops()), "per_frame": steps, "mean_later_frames": float(np.mean(steps[2:])) if len(steps) > 2 else None}
        print(name, json.dumps(found["models"][name]), flush=True)
    Path(args.out).write_text(json.dumps(found, indent=1))
    shutil.rmtree(work)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
