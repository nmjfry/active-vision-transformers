"""The single-glimpse object benchmark: for each object of objects_test.json, one glimpse (or prompt) at the centre of mass of
its ground-truth mask; the object's mask IoU and its depth error inside the ground-truth mask.

Scenes: the centre 480 px square of the NYUv2 test image, resized (bicubic) to each method's side. The COM is in px of the
480 px square; a method whose scene is S px gets it scaled by S / 480 (floored to a pixel for our model and STT, whose
fixations are integer pixels; CanViT takes it as a float centre).

Feature methods give DINOv3-space features, decoded by the shared heads (heads.py): the mask head with the COM as the point
((x, y) / 480 in [0, 1]) and the depth head. Mask methods give a mask. Every prediction is resized to the 480 px square
(bilinear, logits or log depth) and scored there:
  iou       |pred & gt| / |pred | gt|, pred = logit > 0
  depth     inside gt mask & the Eigen crop's rows (45 to 470) & gt depth > 0, in metres, no scaling: AbsRel, RMSE,
            delta1 (max(p/t, t/p) < 1.25); and the same after scaling the prediction by median(t) / median(p) ("_med").

    W=$EXPERIMENTS_WORK/com_glance
    python bench.py --methods ours512,canvit_full,canvit128,canvit256,dino512,ours720,dino720,stt512,stt720,stt1280 \
    (extra, added later: canvit_full+128, CanViT-B's full view then a 128 px glimpse at the COM on one canvas)
        --mask-head $W/head_mask_nyu.pt --depth-head $W/head_depth_nyu.pt --out $W/results/main.jsonl [--shard 0/2] [--limit N]
DINOv3's features are read from $W/feats/ (extract_feats.py); saved predictions go to $W/preds/ unless --preds-dir says.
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
from heads import load_head, to_px

FEAT = {"ours512": 512, "ours512_p3": 512, "canvit_full": 512, "canvit128": 512, "canvit256": 512, "canvit_full+128": 512, "dino512": 512,
        "ours720": 720, "ours720_z0.5": 720, "ours720_z2": 720, "dino720": 720}
MASK = {"stt512": 512, "stt720": 720, "stt1280": 1280}
PER_IMAGE = {"canvit_full", "dino512", "dino720"}           # the same features for every object of an image


def eigen_rows():
    v = np.zeros((480, 480), bool)
    v[45:471] = True
    return v


def depth_metrics(p, t):
    """p, t (n,) metres -> dict."""
    out = {}
    for suf, q in (("", p), ("_med", p * (np.median(t) / max(np.median(p), 1e-6)))):
        r = np.maximum(q / t, t / q)
        out["absrel" + suf] = float(np.mean(np.abs(q - t) / t))
        out["rmse" + suf] = float(np.sqrt(np.mean((q - t) ** 2)))
        out["delta1" + suf] = float(np.mean(r < 1.25))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", required=True)
    ap.add_argument("--mask-head", required=True)
    ap.add_argument("--depth-head", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=0, help="only the first N images (of this shard)")
    ap.add_argument("--images", default="", help="comma-separated image indices (overrides shard and limit)")
    ap.add_argument("--save-preds", default="", help="comma-separated object indices whose predictions are saved")
    ap.add_argument("--preds-dir", default="", help="default: $EXPERIMENTS_WORK/com_glance/preds")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tag", default="", help="appended to every method name in the output (e.g. _teaserhead: another mask head)")
    ap.add_argument("--mask-only", action="store_true", help="no depth in the output (a run that only changes the mask head)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    dev = a.device
    methods = a.methods.split(",")
    assert all(m in FEAT or m in MASK for m in methods), methods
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
        if a.limit:
            imgs = imgs[:a.limit]
    save = {int(x) for x in a.save_preds.split(",") if x}
    if save:
        a.preds_dir = a.preds_dir or str(paths.work("com_glance", "preds"))
        Path(a.preds_dir).mkdir(parents=True, exist_ok=True)

    mhead = load_head(a.mask_head, "mask", dev)
    dhead = load_head(a.depth_head, "depth", dev)
    if any(m.startswith("dino") for m in methods):
        feats = paths.work("com_glance", "feats")
        test_meta = json.load(open(feats / "test_meta.json"))
        row = {k: i for i, (k, _, _) in enumerate(test_meta)}
        dino = {s: np.load(feats / f"test{s}.npy", mmap_mode="r") for s in (512, 720)}
    import methods as M
    ours = {}
    if any(m.startswith("ours720") for m in methods):
        ours["720"] = M.Ours("720", dev)
    if "ours512" in methods:                                  # ours in the benchmark: 1 pass a glimpse
        ours["512"] = M.Ours("512", dev, passes=1)
    if "ours512_p3" in methods:                               # the file's default, 3 passes (superseded; appendix only)
        ours["512p3"] = M.Ours("512", dev, passes=3)
    cv = M.CanViTB(dev) if any(m.startswith("canvit") for m in methods) else None
    stt = M.STT(dev) if any(m in MASK for m in methods) else None
    EV = eigen_rows()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fo = open(a.out, "a")
    t0 = time.time()
    nobj = 0
    for ii, k in enumerate(imgs):
        oi = by_img[k]
        O = [objs[i] for i in oi]
        n = len(O)
        img = nyu.rgb(k)
        gt_inst = nyu.crop(nyu.inst(k))
        gt_dep = nyu.crop(nyu.depth(k))
        com = np.array([o["com"] for o in O], dtype=np.float64)                 # (n, 2) px of the 480 px square
        pts = torch.from_numpy(com / 480.0).float()
        scenes = {s: nyu.scene(k, s, img=img) for s in sorted({FEAT.get(m) or MASK.get(m) for m in methods})}
        fixi = {s: torch.from_numpy(np.clip(np.floor(com * s / 480.0), 0, s - 1).astype(np.int64)) for s in scenes}
        preds = {}                                                              # method -> (mask (n, 480, 480) bool, depth or None)
        extra = {}
        with torch.no_grad():
            for m in methods:
                if m in FEAT:
                    s = FEAT[m]
                    if m == "ours512":
                        f = ours["512"](scenes[512], fixi[512])
                    elif m == "ours512_p3":
                        f = ours["512p3"](scenes[512], fixi[512])
                    elif m.startswith("ours720"):
                        z = float(m.split("_z")[1]) if "_z" in m else 1.0      # the name's number: the scene reduced z times
                        f = ours["720"](scenes[720], fixi[720], zoom=1.0 / z)  # (the inverse of the paper's zoom factor)
                    elif m == "canvit_full":
                        f, _ = cv(scenes[512], [(256.0, 256.0)], 512)
                    elif m in ("canvit128", "canvit256"):
                        f, corner = cv(scenes[512], torch.from_numpy(com * 512 / 480.0).float(), int(m[6:]))
                        extra[m] = corner.numpy()
                    elif m == "canvit_full+128":                   # extra row: the full view, then 128 px at the COM
                        f, corners = cv.seq(scenes[512], [(torch.full((n, 2), 256.0), 512),
                                                          (torch.from_numpy(com * 512 / 480.0).float(), 128)])
                        extra[m] = corners[1].numpy()
                    else:
                        f = torch.from_numpy(dino[s][row[k]].astype(np.float32)).view(1, s // 16, s // 16, 768)
                    f = f.to(dev)
                    fm = f.expand(n, -1, -1, -1) if f.shape[0] == 1 else f
                    lg = to_px(mhead(fm, pts.to(dev)), 480).cpu()
                    if a.mask_only:
                        preds[m] = (lg > 0, None)
                        continue
                    dl = to_px(dhead(f), 480).cpu()
                    dl = dl.expand(n, -1, -1) if dl.shape[0] == 1 else dl
                    preds[m] = (lg > 0, torch.exp(dl))
                else:
                    S = MASK[m]
                    hwc = scenes[S].permute(1, 2, 0).contiguous()
                    ms = []
                    for j in range(n):
                        lg, _ = stt(hwc, fixi[S][j].tolist())
                        ms.append(to_px(lg[None], 480)[0] > 0)
                    preds[m] = (torch.stack(ms), None)
        for j, (i, o) in enumerate(zip(oi, O)):
            gt = gt_inst == o["id"]
            dv = gt & EV & (gt_dep > 0)
            for m in methods:
                pm = preds[m][0][j].numpy()
                inter, union = int((pm & gt).sum()), int((pm | gt).sum())
                rec = {"obj": i, "image": k, "method": m + a.tag, "iou": inter / max(union, 1), "pred_area": int(pm.sum())}
                if preds[m][1] is not None:
                    rec.update(depth_metrics(preds[m][1][j].numpy()[dv].astype(np.float64), gt_dep[dv].astype(np.float64)))
                    rec["n_depth_px"] = int(dv.sum())
                fo.write(json.dumps(rec) + "\n")
            if i in save:
                np.savez_compressed(Path(a.preds_dir) / f"obj{i:05d}.npz",
                                    **{f"mask_{m}{a.tag}": preds[m][0][j].numpy() for m in methods},
                                    **{f"depth_{m}{a.tag}": preds[m][1][j].numpy().astype(np.float16) for m in methods
                                       if preds[m][1] is not None},
                                    **{f"corner_{m}{a.tag}": extra[m][j] for m in extra})
        fo.flush()
        nobj += n
        if ii % 10 == 0 or ii == len(imgs) - 1:
            el = time.time() - t0
            print(f"image {ii + 1}/{len(imgs)} ({nobj} objects), {el / 60:.1f} min, {el / nobj:.2f} s an object, "
                  f"about {el / (ii + 1) * (len(imgs) - ii - 1) / 60:.0f} min left", flush=True)
    fo.close()
    print("done", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
