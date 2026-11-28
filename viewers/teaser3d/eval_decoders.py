"""Do the decoded depth and masks improve with glances? On the held-out images of extract.py's data (the last --val), the
model (every3_loop_720) glances at --k random places (seeded, uniform over the scene); after each count in --counts its
predicted features are decoded, and so are DINOv3's own features of the whole scene (the full view).

  depth: the scale-and-shift normalised L1 error against Depth Anything V2 Small (decoders.normalise_disp), and the same
         restricted to the 4G x 4G pixels within 96 px of a glance so far ("near") and farther than 192 px ("far");
  mask:  IoU at 0.5 against the true mask, the prompt at the mask's most interior pixel.

    python eval_decoders.py --datasets DATASETS [--n 100] [--k 16] [--counts 1,2,4,8,16]

DATASETS is the folder extract.py read the images from (ytvos2019/, sa1b/).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path += [str(p) for p in HERE.parents if (p / "avit" / "__init__.py").exists()][:1]      # in the repository: its own avit
import avit                                # noqa: E402
from avit.fovea import FRAMES              # noqa: E402
from decoders import load_heads, normalise_disp      # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", required=True, help="the folder extract.py read the images from (ytvos2019/, sa1b/)")
    ap.add_argument("--data", default=str(HERE / "data"))
    ap.add_argument("--val", type=int, default=200)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--counts", default="1,2,4,8,16")
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    DS = Path(a.datasets).expanduser()
    counts = [int(c) for c in a.counts.split(",")]
    d = Path(a.data)
    meta = json.load(open(d / "meta.json"))["images"]
    feats = np.load(d / "feats.npy", mmap_mode="r")
    depth = np.load(d / "depth.npy", mmap_mode="r")
    masks = np.load(d / "masks.npy", mmap_mode="r")
    mimg = np.load(d / "mask_img.npy")
    N = len(meta)
    held = list(range(N - a.val, N))[:a.n]
    m = avit.load(str(HERE / "models/every3_loop_720.pt"), device="cpu")
    h = load_heads([HERE / "head_depth.pt", HERE / "head_mask.pt"])
    G, S = m.frame.grid, m.frame.scene
    P = 4 * G
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:P, 0:P]
    cx, cy = (xx + 0.5) * S / P, (yy + 0.5) * S / P
    rows = {c: {"depth": [], "near": [], "far": [], "iou": []} for c in counts}
    full = {"depth": [], "iou": []}
    for n_i, i in enumerate(held):
        src, k = meta[i]
        path = DS / (f"sa1b/sa_{k}.jpg" if src == "sa1b" else f"ytvos2019/train/JPEGImages/{k[0]}/{k[1]}.jpg")
        scene = avit.scene_from_image(Image.open(path).convert("RGB"), FRAMES["720"])
        fx = torch.from_numpy(rng.integers(0, S, size=(a.k, 2)))
        out = m.run(scene, fx, counts=counts, return_canvas=False)
        pf = out["features"][0]                                                       # (len(counts), G, G, 768)
        tf = torch.from_numpy(np.asarray(feats[i], dtype=np.float32)).view(1, G, G, 768)
        tgt = normalise_disp(torch.from_numpy(np.asarray(depth[i], dtype=np.float32))[None])[0]
        mi = np.nonzero(mimg == i)[0]
        pts, gts = [], []
        for j in mi:
            b = masks[j] > 127
            if b.sum() < 4:
                continue
            dt = ndimage.distance_transform_edt(b)
            y, x = np.unravel_index(int(dt.argmax()), dt.shape)
            pts.append(((x + 0.5) / P, (y + 0.5) / P))
            gts.append(torch.from_numpy(b))
        with torch.no_grad():
            dp = normalise_disp(h["depth"](torch.cat([pf, tf])))                        # (len(counts) + 1, P, P)
            err = (dp - tgt).abs()
            for c_i, c in enumerate(counts):
                seen = fx[:c].numpy()
                dist = np.min(np.hypot(cx[None] - seen[:, 0, None, None], cy[None] - seen[:, 1, None, None]), 0)
                e = err[c_i].numpy()
                rows[c]["depth"].append(float(e.mean()))
                if (dist < 96).any():
                    rows[c]["near"].append(float(e[dist < 96].mean()))
                if (dist > 192).any():
                    rows[c]["far"].append(float(e[dist > 192].mean()))
            full["depth"].append(float(err[-1].mean()))
            for pt, gt in zip(pts, gts):
                f_all = torch.cat([pf, tf])
                lg = h["mask"](f_all, torch.tensor([pt], dtype=torch.float32).expand(len(f_all), 2)) > 0
                iou = ((lg & gt).sum((1, 2)).float() / (lg | gt).sum((1, 2)).clamp(min=1).float()).tolist()
                for c_i, c in enumerate(counts):
                    rows[c]["iou"].append(iou[c_i])
                full["iou"].append(iou[-1])
        if n_i % 20 == 0:
            print(f"{n_i + 1}/{len(held)}", flush=True)
    res = {"n_images": len(held), "glances": a.k, "counts": counts,
           "model": {c: {k2: (float(np.mean(v)) if v else None) for k2, v in r.items()} for c, r in rows.items()},
           "full_view": {k2: float(np.mean(v)) for k2, v in full.items()}, "n_masks": len(full["iou"])}
    print(f"{'glances':>8} {'depth L1':>9} {'near':>7} {'far':>7} {'mask IoU':>9}")
    for c in counts:
        r = res["model"][c]
        print(f"{c:>8} {r['depth']:9.3f} {r['near'] or float('nan'):7.3f} {r['far'] or float('nan'):7.3f} {r['iou']:9.3f}")
    print(f"{'full':>8} {res['full_view']['depth']:9.3f} {'':>7} {'':>7} {res['full_view']['iou']:9.3f}   (DINOv3's own features)")
    json.dump(res, open(HERE / "eval_decoders.json", "w"), indent=1)


if __name__ == "__main__":
    main()
