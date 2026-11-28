"""SAM ViT-H (or, --model sam2.1_tiny, SAM 2.1 Hiera-tiny) on the single-glimpse object benchmark: for each test image, the image encoder once on the 480 px centre square
(SamPredictor resizes it to 1024 px), then one positive point at each object's COM (px of the square), multimask output, the
mask with the highest predicted IoU. Writes bench.py's format (method "sam_vit_h"; no depth).

    python run_sam.py --out $EXPERIMENTS_WORK/com_glance/results/sam.jsonl [--shard 0/1] [--device cpu|cuda] [--save-preds 12,345]
Needs the segment_anything package. The weights: SAM_CKPT (SAM ViT-H) or SAM2_DIR
(SAM 2.1). Saved masks go to $EXPERIMENTS_WORK/com_glance/preds_sam/ unless --preds-dir says.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import nyu
import paths  # experiments/shared/paths.py, put on sys.path by nyu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--images", default="")
    ap.add_argument("--skip-done", action="store_true", help="skip images already in --out")
    ap.add_argument("--save-preds", default="")
    ap.add_argument("--preds-dir", default="", help="default: $EXPERIMENTS_WORK/com_glance/preds_sam")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--model", default="sam_vit_h", choices=("sam_vit_h", "sam2.1_tiny"))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    import methods as M
    objs = json.load(open(nyu.HERE / "objects_test.json"))
    by_img = {}
    for i, o in enumerate(objs):
        by_img.setdefault(o["image"], []).append(i)
    imgs = sorted(by_img)
    if a.images:
        imgs = [int(x) for x in a.images.split(",")]
    else:
        si, sn = (int(x) for x in a.shard.split("/"))
        imgs = imgs[si::sn]
    if a.skip_done and Path(a.out).exists():
        done = {json.loads(l)["image"] for l in open(a.out) if json.loads(l)["method"] == a.model}
        imgs = [k for k in imgs if k not in done]
    save = {int(x) for x in a.save_preds.split(",") if x}
    if save:
        a.preds_dir = a.preds_dir or str(paths.work("com_glance", "preds_sam"))
        Path(a.preds_dir).mkdir(parents=True, exist_ok=True)
    sam = M.SAM(a.device) if a.model == "sam_vit_h" else M.SAM2(a.device)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fo = open(a.out, "a")
    t0 = time.time()
    for ii, k in enumerate(imgs):
        sq = nyu.crop(nyu.rgb(k))
        gt_inst = nyu.crop(nyu.inst(k))
        sam.set_image(sq)
        for i in by_img[k]:
            o = objs[i]
            m, s, ss = sam(o["com"])
            gt = gt_inst == o["id"]
            inter, union = int((m & gt).sum()), int((m | gt).sum())
            fo.write(json.dumps({"obj": i, "image": k, "method": a.model, "iou": inter / max(union, 1),
                                 "pred_area": int(m.sum()), "score": s, "scores": [float(x) for x in ss]}) + "\n")
            if i in save:
                np.savez_compressed(Path(a.preds_dir) / f"obj{i:05d}_{a.model}.npz", **{f"mask_{a.model}": m})
        fo.flush()
        if ii % 10 == 0 or ii == len(imgs) - 1:
            el = time.time() - t0
            print(f"image {ii + 1}/{len(imgs)}, {el / 60:.1f} min, about {el / (ii + 1) * (len(imgs) - ii - 1) / 60:.0f} min left",
                  flush=True)
    fo.close()
    print("done", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
