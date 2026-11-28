"""SAM 2.1 on DAVIS cut to the centre square, where an object may enter after the first frame: the official tools/vos_inference.py's
vos_separate_inference_per_object, the path its --track_object_appearing_later_in_video flag runs (each object from the first frame
its given mask is non-empty), with the same predictor settings as the earlier runs. It is given square_davis.py's
Prompts/480p, where each object appears from the frame the protocol starts it (its first cell of the 32 x 32 grid). Run in SAM 2's
container.

  python sam2_late.py --model t OUT          DAVIS_ROOT, SAM2_SRC and SAM2_WEIGHTS from the environment; masks to OUT/pred"""
from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path

import torch


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("t", "b+"), required=True)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    from sam2.build_sam import build_sam2_video_predictor

    src = Path(os.environ["SAM2_SRC"])
    spec = importlib.util.spec_from_file_location("official_vos", src / "tools/vos_inference.py")
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    config, weights = {"t": ("configs/sam2.1/sam2.1_hiera_t.yaml", "sam2.1_hiera_tiny.pt"), "b+": ("configs/sam2.1/sam2.1_hiera_b+.yaml", "sam2.1_hiera_base_plus.pt")}[args.model]
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    predictor = build_sam2_video_predictor(config, str(Path(os.environ["SAM2_WEIGHTS"]) / weights), device="cuda", apply_postprocessing=False,
                                           hydra_overrides_extra=["++model.non_overlap_masks=true"], vos_optimized=True)
    root = Path(os.environ["DAVIS_ROOT"])
    for name in (root / "ImageSets/2017/val.txt").read_text().split():
        official.vos_separate_inference_per_object(predictor=predictor, base_video_dir=str(root / "JPEGImages/480p"), input_mask_dir=str(root / "Prompts/480p"),
                                                   output_mask_dir=str(args.out / "pred"), video_name=name)
        print("done", name, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
