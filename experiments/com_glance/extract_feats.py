"""DINOv3 ViT-B/16 patch features of NYUv2 squares, at 720 px (45 x 45) and 512 px (32 x 32), for the decoders (CPU).

train: each of the 795 train images, 480 x 480 squares at columns 0, 80 and 160 (3 per image; --flips 1 adds mirrored copies,
       not used: it would have doubled the time).
       Only full-height 480 px squares are used, so that every sample has the test scenes' field of view (the depth is
       metric, and a smaller crop enlarged would look nearer than it is).
test:  each of the 654 test images, the centre square (column 80), not mirrored. These are also the DINOv3 reference.
Features are exactly avit.teacher.Teacher's (frame "720" and "crop512": the scene area-resized to 16 G px, the
patch tokens after DINOv3's final norm), stored as float16.

    python extract_feats.py --split train|test [--threads 12]
-> feats/{split}720.npy (N, 2025, 768), feats/{split}512.npy (N, 1024, 768), feats/{split}_meta.json [[image, x0, flip], ...]
in $EXPERIMENTS_WORK/com_glance/ (they are not kept in the repository). DINOv3's weights: DINOV3_DIR.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

import nyu
import paths  # experiments/shared/paths.py, put on sys.path by nyu

paths.avit()
from avit.fovea import FRAMES          # noqa: E402
from avit.teacher import Teacher       # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("train", "test"), required=True)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--flips", type=int, default=0, help="1: each square also mirrored (twice the time; not used)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    ids = nyu.splits()[a.split]
    flips = (0, 1) if a.flips else (0,)
    samples = [(k, x0, fl) for k in ids for x0 in (0, 80, 160) for fl in flips] if a.split == "train" else [(k, 80, 0) for k in ids]
    out = paths.work("com_glance", "feats")
    out.mkdir(parents=True, exist_ok=True)
    N = len(samples)
    dino = paths.get("DINOV3_DIR")
    T = {720: Teacher(dino, "cpu", frame=FRAMES["720"]), 512: Teacher(dino, "cpu", frame=FRAMES["crop512"])}
    mm = {s: np.lib.format.open_memmap(out / f"{a.split}{s}.npy", mode="w+", dtype=np.float16,
                                       shape=(N, (s // 16) ** 2, 768)) for s in T}
    json.dump(samples, open(out / f"{a.split}_meta.json", "w"))
    t0 = time.time()
    imgs = {}
    for i in range(0, N, a.batch):
        chunk = samples[i:i + a.batch]
        for s, teach in T.items():
            sc = torch.stack([nyu.scene(k, s, x0, bool(fl), img=imgs.setdefault(k, nyu.rgb(k))) for k, x0, fl in chunk])
            with torch.no_grad():
                mm[s][i:i + len(chunk)] = teach(sc).numpy().astype(np.float16)
        imgs = {k: v for k, v in imgs.items() if k == chunk[-1][0]}
        if (i // a.batch) % 50 == 0:
            el = time.time() - t0
            print(f"{i + len(chunk)}/{N}, {el / 60:.1f} min, about {el / (i + len(chunk)) * (N - i - len(chunk)) / 60:.0f} min left",
                  flush=True)
    for v in mm.values():
        v.flush()
    (out / f"{a.split}_DONE").write_text(f"{N} samples, {time.time() - t0:.0f} s\n")
    print("done", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
