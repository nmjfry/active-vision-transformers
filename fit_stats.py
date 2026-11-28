#!/usr/bin/env python3
"""The standardisation statistics: per position and channel, the mean and std of the teacher's features (DINOv3 ViT-B/16's, or
another backbone's with --backbone) over N training scenes of SA-V, in one frame. Each frame needs its own: --frame crop512
(the default; DINOv3 on the 512 px crops, 32 x 32 cells) or --frame 720 (45 x 45 cells, DINOv3 at 720 px).
train_canvas.py --fit-stats-if-missing N fits them the same way in a run's first job.

    python fit_stats.py --data $SAV --weights $DV3 --frame crop512 --n 2048       # stats_crop512.pt (SAV, DV3: as in the README)
    python fit_stats.py --data $SAV --backbone pe_spatial_b16 --weights $PE --frame crop512 --n 2048   # stats_pe_spatial_b16_crop512.pt

The file records the backbone ("backbone"), and the trainer and avit.load refuse statistics of another. Without --out the file
is stats_<frame>.pt, or stats_<NAME>_<frame>.pt for another backbone.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

from avit import data as D
from avit.backbones import DEFAULT, REGISTRY
from avit.fovea import FRAMES
from avit.teacher import Teacher


@torch.no_grad()
def fit(sav, teacher, n, workers, out, frame=None):
    """The mean and std per position and channel of DINOv3's features over n training scenes (seed 777, batches of 16) of the
    frame, written whole to out (a temporary file moved into place, so a job reading it never sees half a file)."""
    Path(out).parent.mkdir(parents=True, exist_ok=True)    # before the fit, not after it: a missing folder would lose it
    s1 = s2 = None
    seen = 0
    for scenes in D.loader(D.Scenes(sav, sav.train, 777, frame), 16, workers, 4):
        t = teacher(scenes.cuda(non_blocking=True)).double()
        s1 = t.sum(0) if s1 is None else s1 + t.sum(0)
        s2 = t.pow(2).sum(0) if s2 is None else s2 + t.pow(2).sum(0)
        seen += t.shape[0]
        if seen >= n:
            break
    mean = s1 / seen
    std = (s2 / seen - mean.pow(2)).clamp(min=1e-8).sqrt()
    tmp = Path(f"{out}.tmp{os.getpid()}")
    torch.save({"mean": mean.float().cpu(), "std": std.float().cpu(), "n": seen, "backbone": teacher.bb.name}, tmp)
    os.replace(tmp, out)
    print(f"stats from {seen} training scenes -> {out}; mean |mean| {float(mean.abs().mean()):.4f}, mean std {float(std.mean()):.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", "--dinov3", dest="dinov3", required=True, help="the backbone's weights folder")
    ap.add_argument("--backbone", default=None, choices=list(REGISTRY), help="default DINOv3 ViT-B/16")
    ap.add_argument("--frame", choices=list(FRAMES), default="crop512", help="the scene and canvas (avit/fovea.py)")
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="", help="default stats_<frame>.pt, or stats_<backbone>_<frame>.pt for another backbone")
    a = ap.parse_args()
    frame = FRAMES[a.frame]
    out = a.out or (f"stats_{a.frame}.pt" if (a.backbone or DEFAULT) == DEFAULT else f"stats_{a.backbone}_{a.frame}.pt")
    fit(D.SAV(a.data), Teacher(a.dinov3, "cuda", frame, backbone=a.backbone), a.n, a.workers, out, frame)


if __name__ == "__main__":
    main()
