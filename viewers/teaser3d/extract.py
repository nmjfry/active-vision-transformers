"""Training data for the two decoders of the teaser viewer (CPU).

Images: one frame of each YouTube-VOS 2019 training video (the annotated frame with the most objects; whole objects such as
people, animals and vehicles) and SA-1B images with object masks in pseudo_sa1b (one SA-1B annotation per record, mostly
small things). For each, the 720 px scene (the centre square, as avit.scene_from_image), and on it
  feats.npy   (N, 2025, 768) float16  DINOv3 ViT-B/16's patch features of the scene (45 x 45), exactly the targets of
                                      every3_loop_720 (avit.teacher.Teacher, frame "720"), in float32
  depth.npy   (N, 180, 180) float16   Depth Anything V2 Small's relative disparity of the scene (input 518 px), area-averaged
  masks.npy   (M, 180, 180) uint8     each object mask cut to the scene: the share of each 4 x 4 px cell inside the mask
  mask_img.npy (M,) int32             the image each mask belongs to
  meta.json                            the image ids and the order
Masks are kept when at least 60% of the mask lies in the square and it covers 0.1% to 60% of the scene.

    python extract.py --datasets DATASETS --ytvos 3471 --sa1b 1000 --out data

DATASETS holds ytvos2019/train/ (JPEGImages, Annotations, meta.json), sa1b/ (sa_<id>.jpg) and pseudo_sa1b/train/
(records.json, masks_rle.json). DINOv3 and Depth Anything are read from the viewer's assets folder (assets/ here, or the folder
TEASER3D_ASSETS names), as server.py reads them; TEASER3D_PYLIB may name a folder of packages for transformers.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pycocotools import mask as mask_utils

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path += [str(p) for p in HERE.parents if (p / "avit" / "__init__.py").exists()][:1]      # in the repository: its own avit
if os.environ.get("TEASER3D_PYLIB"):
    sys.path.insert(1, os.environ["TEASER3D_PYLIB"])
from avit.data import scene_from_image       # noqa: E402
from avit.fovea import FRAMES                # noqa: E402
from avit.teacher import Teacher             # noqa: E402

ASSETS = Path(os.environ.get("TEASER3D_ASSETS") or HERE / "assets").expanduser()
DS = None                                    # the datasets' folder (--datasets)
S, OUT_PX, DA_PX = 720, 180, 518
MU = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
SD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def main():
    global DS
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", required=True, help="the folder with ytvos2019/, sa1b/ and pseudo_sa1b/ (module docstring)")
    ap.add_argument("--ytvos", type=int, default=3471)
    ap.add_argument("--sa1b", type=int, default=1000)
    ap.add_argument("--out", default=str(HERE / "data"))
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    DS = Path(a.datasets).expanduser()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    rec = json.load(open(DS / "pseudo_sa1b/train/records.json"))["records"]
    rle = json.load(open(DS / "pseudo_sa1b/train/masks_rle.json"))
    by_img: dict[int, list[int]] = {}
    for i, r in enumerate(rec):
        by_img.setdefault(int(r["image_id"]), []).append(i)
    sa = sorted(k for k in by_img if (DS / f"sa1b/sa_{k}.jpg").exists())
    rng = np.random.default_rng(0)
    rng.shuffle(sa)
    yv = ytvos_frames()
    rng.shuffle(yv)
    ids = [("ytvos", v) for v in yv[:a.ytvos]] + [("sa1b", k) for k in sa[:a.sa1b]]
    rng.shuffle(ids)                                                               # so that any held-out tail mixes both
    print(f"{len(yv)} YouTube-VOS frames and {len(sa)} SA-1B images with masks; {len(ids)} used", flush=True)

    teach = Teacher(ASSETS / "dinov3_vitb16", "cpu", frame=FRAMES["720"])
    from transformers import AutoModelForDepthEstimation
    da = AutoModelForDepthEstimation.from_pretrained(str(ASSETS / "depth_anything_v2_small")).eval()

    N = len(ids)
    feats = np.lib.format.open_memmap(out / "feats.npy", mode="w+", dtype=np.float16, shape=(N, 45 * 45, 768))
    depth = np.lib.format.open_memmap(out / "depth.npy", mode="w+", dtype=np.float16, shape=(N, OUT_PX, OUT_PX))
    masks, mimg = [], []
    t0 = time.time()
    for n, (src, k) in enumerate(ids):
        im = Image.open(DS / f"sa1b/sa_{k}.jpg" if src == "sa1b" else DS / f"ytvos2019/train/JPEGImages/{k[0]}/{k[1]}.jpg").convert("RGB")
        W, H = im.size
        s = min(W, H)
        x0, y0 = (W - s) // 2, (H - s) // 2
        scene = scene_from_image(im, FRAMES["720"])[None]                          # (1, 3, 720, 720) uint8
        with torch.no_grad():
            feats[n] = teach(scene)[0].numpy().astype(np.float16)
            x = F.interpolate(scene.float() / 255, size=(DA_PX, DA_PX), mode="area")
            d = da(pixel_values=(x - MU) / SD).predicted_depth.float()[:, None]      # (1, 1, 518, 518)
            depth[n] = F.interpolate(d, size=(OUT_PX, OUT_PX), mode="area")[0, 0].numpy().astype(np.float16)
        if src == "sa1b":
            full = (mask_utils.decode(rle[j]).astype(np.float32) for j in by_img[k])
        else:
            lab = np.asarray(Image.open(DS / f"ytvos2019/train/Annotations/{k[0]}/{k[1]}.png"))
            full = ((lab == o).astype(np.float32) for o in np.unique(lab) if o != 0)
        for m in full:                                                               # (H, W)
            if m.shape != (H, W):
                continue
            tot = m.sum()
            c = m[y0:y0 + s, x0:x0 + s]
            if tot == 0 or c.sum() < 0.6 * tot:
                continue
            c = F.adaptive_avg_pool2d(torch.from_numpy(c)[None, None], OUT_PX)[0, 0]
            if not 0.001 <= float(c.mean()) <= 0.6:
                continue
            masks.append((c * 255).round().byte().numpy())
            mimg.append(n)
        if n % 100 == 0 or n == N - 1:
            el = time.time() - t0
            print(f"{n + 1}/{N} images, {len(masks)} masks, {el / 60:.1f} min, about {el / (n + 1) * (N - n - 1) / 60:.0f} min left",
                  flush=True)
    feats.flush()
    depth.flush()
    np.save(out / "masks.npy", np.stack(masks))
    np.save(out / "mask_img.npy", np.array(mimg, dtype=np.int32))
    json.dump({"images": [[src, k] for src, k in ids], "scene": S, "grid": 45, "out_px": OUT_PX,
               "teacher": "DINOv3 ViT-B/16, frame 720, float32 on the CPU", "depth": "Depth Anything V2 Small, 518 px, area to 180"},
              open(out / "meta.json", "w"), indent=1)
    print("done", N, "images", len(masks), "masks", flush=True)


def ytvos_frames():
    """(video, frame) for each YouTube-VOS 2019 training video: the annotated frame with the most objects, the middle such
    frame on a tie."""
    meta = json.load(open(DS / "ytvos2019/train/meta.json"))["videos"]
    out = []
    for v, d in sorted(meta.items()):
        cnt: dict[str, int] = {}
        for o in d["objects"].values():
            for f in o["frames"]:
                cnt[f] = cnt.get(f, 0) + 1
        if not cnt:
            continue
        top = max(cnt.values())
        best = sorted(f for f, c in cnt.items() if c == top)
        f = best[len(best) // 2]
        if (DS / f"ytvos2019/train/JPEGImages/{v}/{f}.jpg").exists() and (DS / f"ytvos2019/train/Annotations/{v}/{f}.png").exists():
            out.append((v, f))
    return out


if __name__ == "__main__":
    main()
