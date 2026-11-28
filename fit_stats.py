#!/usr/bin/env python3
"""Fit the standardisation statistics of the training target.

The statistics are the mean and std of the teacher features, per position and channel, over N training scenes of SA-V. The
teacher is DINOv3 ViT-B/16 by default. Use --backbone for another one. Each frame needs its own statistics: use --frame
crop512 (the default, 512 px scenes with 32 x 32 cells) or --frame 720 (720 px scenes with 45 x 45 cells). train_canvas.py
fits them in the same way on the first run if the file does not exist (--fit-stats-if-missing N).

    python fit_stats.py --data $SAV --weights $DV3 --frame crop512 --n 2048       # stats_crop512.pt (SAV, DV3: as in the README)
    python fit_stats.py --data $SAV --backbone pe_spatial_b16 --weights $PE --frame crop512 --n 2048   # stats_pe_spatial_b16_crop512.pt

If you do not pass --out, the file is saved as stats_<frame>.pt, or stats_<NAME>_<frame>.pt for another backbone. The file
records the backbone ("backbone"). The training script and avit.load refuse statistics from a different backbone.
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
    """Fit the mean and std of the teacher features, per position and channel, over n training scenes of the frame, and save
    them to out. The file is written under a temporary name and then moved into place, so a job that reads it never sees half
    a file."""
    Path(out).parent.mkdir(parents=True, exist_ok=True)    # before the fit, so that a missing folder cannot lose the result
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
    ap.add_argument("--data", required=True, help="prepared data folder, as for train_canvas.py")
    ap.add_argument("--weights", "--dinov3", dest="dinov3", required=True, help="folder with the pretrained weights")
    ap.add_argument("--backbone", default=None, choices=list(REGISTRY), help="backbone to use (default: DINOv3 ViT-B/16)")
    ap.add_argument("--frame", choices=list(FRAMES), default="crop512", help="scene and canvas size (see avit/fovea.py)")
    ap.add_argument("--n", type=int, default=2048, help="number of training scenes to fit on (default: 2048)")
    ap.add_argument("--workers", type=int, default=8, help="number of data-loading processes (default: 8)")
    ap.add_argument("--out", default="", help="file to write (default: stats_<frame>.pt, or stats_<backbone>_<frame>.pt)")
    a = ap.parse_args()
    frame = FRAMES[a.frame]
    out = a.out or (f"stats_{a.frame}.pt" if (a.backbone or DEFAULT) == DEFAULT else f"stats_{a.backbone}_{a.frame}.pt")
    fit(D.SAV(a.data), Teacher(a.dinov3, "cuda", frame, backbone=a.backbone), a.n, a.workers, out, frame)


if __name__ == "__main__":
    main()
