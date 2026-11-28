"""The depth head on DINOv3's own features of the 654 NYUv2 test centre squares (whole scene, the usual protocol): AbsRel,
RMSE and delta1 over the pixels of the square inside the Eigen crop's rows (45 to 470), per image, then averaged over images.
At both grids (720 px, 45 x 45; 512 px, 32 x 32). The object-level numbers are bench.py's.

    python eval_depth_test.py [--head HEAD]  ->  results/depth_test_dino.json
The head is $EXPERIMENTS_WORK/com_glance/head_depth_nyu.pt unless --head says; the features are those of
$EXPERIMENTS_WORK/com_glance/feats/ (extract_feats.py).
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

import nyu
import paths  # experiments/shared/paths.py, put on sys.path by nyu
from heads import load_head, to_px


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", default="", help="default: $EXPERIMENTS_WORK/com_glance/head_depth_nyu.pt")
    ap.add_argument("--out", default=str(nyu.HERE / "results/depth_test_dino.json"))
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    head = load_head(a.head or paths.work("com_glance", "head_depth_nyu.pt"), "depth")
    feats = paths.work("com_glance", "feats")
    meta = json.load(open(feats / "test_meta.json"))
    res = {}
    for s in (720, 512):
        F = np.load(feats / f"test{s}.npy", mmap_mode="r")
        G = s // 16
        ab, rm, d1 = [], [], []
        for j in range(0, len(meta), 16):
            idx = list(range(j, min(j + 16, len(meta))))
            with torch.no_grad():
                p = torch.exp(to_px(head(torch.from_numpy(F[idx].astype(np.float32)).view(-1, G, G, 768)), 480)).numpy()
            for b, i in enumerate(idx):
                t = nyu.crop(nyu.depth(meta[i][0]))[45:471]
                q = p[b][45:471]
                ab.append(np.mean(np.abs(q - t) / t))
                rm.append(np.sqrt(np.mean((q - t) ** 2)))
                d1.append(np.mean(np.maximum(q / t, t / q) < 1.25))
        res[f"dino{s}"] = {"absrel": float(np.mean(ab)), "rmse": float(np.mean(rm)), "delta1": float(np.mean(d1)), "n": len(ab)}
        print(s, res[f"dino{s}"], flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
