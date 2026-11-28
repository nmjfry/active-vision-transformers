"""Train one decoder of the teaser viewer on the CPU: --task depth or --task mask (decoders.py), on extract.py's data.

The last --val images (and their masks) are held out. Training features are DINOv3's own. With probability --blend a sample's
features are blended, with a smooth random weight per cell, towards the 720 px model's mean features per position (its
standardisation statistics), the target unchanged: a feature map that is DINOv3's in some places and near the mean in
others, as the canvas is where it has not looked, should still decode to something smooth rather than noise.

depth: loss = L1 between the scale-and-shift normalised prediction and target (decoders.normalise_disp) + 0.5 x the same
       on their x and y differences at 1, 2 and 4 px.
mask:  one point per mask, inside it (half uniform, half weighted by the distance to the mask's edge); loss = binary cross
       entropy against the mask's cover share + soft Dice.

    python train_decoders.py --task depth --data DATA --out head_depth.pt
    python train_decoders.py --task mask --data DATA --out head_mask.pt

A copy of the teaser viewer's trainer (the viewer is viewers/teaser3d/ in this repository). DATA is
the folder the viewer's extract.py writes (feats.npy, depth.npy, masks.npy, mask_img.npy; not kept in the repository). The
720 px model's statistics come from every3_loop_720.pt in AVIT_MODELS (experiments/shared/paths.py).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from decoders import DepthHead, MaskHead, normalise_disp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "shared"))       # paths.py: the settings for what is not in the repository
import paths  # noqa: E402


def smooth_weights(B, G, rng):
    """(B, G, G, 1) weights in [0, 1], smooth over about a quarter of the grid."""
    w = torch.from_numpy(rng.random((B, 1, 5, 5)).astype(np.float32))
    w = F.interpolate(w, size=(G, G), mode="bicubic", align_corners=False).clamp(0, 1)
    return w.permute(0, 2, 3, 1)


def grad_loss(p, t):
    loss = 0.0
    for s in (1, 2, 4):
        a, b = p[:, ::s, ::s], t[:, ::s, ::s]
        d = a - b
        loss = loss + (d[:, :, 1:] - d[:, :, :-1]).abs().mean() + (d[:, 1:] - d[:, :-1]).abs().mean()
    return loss / 3


def pick_points(masks, rng):
    """masks (B, H, W) uint8 cover shares -> (B, 2) points x, y in [0, 1] inside each mask."""
    pts = []
    for m in masks:
        b = m > 127
        if not b.any():
            b = m == m.max()
        H, W = b.shape
        if rng.random() < 0.5:
            w = b.astype(np.float64)
        else:
            w = ndimage.distance_transform_edt(b)
        w = w.ravel() / w.sum()
        i = rng.choice(w.size, p=w)
        y, x = divmod(int(i), W)
        pts.append(((x + rng.random()) / W, (y + rng.random()) / H))
    return torch.tensor(pts, dtype=torch.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=("depth", "mask"), required=True)
    ap.add_argument("--data", required=True, help="the folder viewers/teaser3d/extract.py wrote (not kept in the repository)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val", type=int, default=200)
    ap.add_argument("--blend", type=float, default=0.5)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--bf16", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    d = Path(a.data)
    feats = np.load(d / "feats.npy", mmap_mode="r")                    # (N, G*G, 768) float16
    N, GG, _ = feats.shape
    G = int(round(math.sqrt(GG)))
    ntr = N - a.val
    mean_pos = torch.load(paths.get("AVIT_MODELS") / "every3_loop_720.pt", map_location="cpu", weights_only=False)["stats"]["mean"]
    mean_pos = mean_pos.float().view(G, G, 768)

    def get_feats(idx, train=True):
        f = torch.from_numpy(np.stack([feats[i] for i in idx]).astype(np.float32)).view(len(idx), G, G, 768)
        if train and a.blend > 0:
            on = torch.from_numpy((rng.random(len(idx)) < a.blend).astype(np.float32))[:, None, None, None]
            w = 1 - on * smooth_weights(len(idx), G, rng)                     # 1: DINOv3's own feature, 0: the mean
            f = w * f + (1 - w) * mean_pos
        return f

    sample = get_feats(rng.choice(ntr, size=min(300, ntr), replace=False), train=False).view(-1, 768)
    if a.task == "depth":
        net = DepthHead()
        cfg = {}
        depth = np.load(d / "depth.npy", mmap_mode="r")
        tr_idx, va_idx = np.arange(ntr), np.arange(ntr, N)
    else:
        net = MaskHead()
        cfg = {}
        masks = np.load(d / "masks.npy", mmap_mode="r")
        mimg = np.load(d / "mask_img.npy")
        tr_idx, va_idx = np.nonzero(mimg < ntr)[0], np.nonzero(mimg >= ntr)[0]
    net.mu.copy_(sample.mean(0))
    net.sd.copy_(sample.std(0).clamp(min=1e-3))
    print(f"{a.task}: {len(tr_idx)} training and {len(va_idx)} held-out samples, grid {G}, "
          f"{sum(p.numel() for p in net.parameters()) / 1e6:.2f} M parameters", flush=True)

    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * s / a.steps)))
    ac = lambda: torch.autocast("cpu", dtype=torch.bfloat16, enabled=bool(a.bf16))

    def batch(idx, train=True, r=None):
        if a.task == "depth":
            f = get_feats(idx, train)
            t = torch.from_numpy(np.stack([depth[i] for i in idx]).astype(np.float32))
            return f, t, None
        f = get_feats(mimg[idx], train)
        m = np.stack([masks[i] for i in idx])
        return f, torch.from_numpy(m.astype(np.float32) / 255), pick_points(m, r or rng)

    def loss_of(f, t, pt):
        with ac():
            p = net(f) if pt is None else net(f, pt)
        p = p.float()
        if a.task == "depth":
            pn, tn = normalise_disp(p), normalise_disp(t)
            return (pn - tn).abs().mean() + 0.5 * grad_loss(pn, tn), p
        bce = F.binary_cross_entropy_with_logits(p, t)
        s = torch.sigmoid(p)
        dice = 1 - (2 * (s * t).sum((1, 2)) + 1) / (s.sum((1, 2)) + t.sum((1, 2)) + 1)
        return bce + dice.mean(), p

    @torch.no_grad()
    def validate():
        net.eval()
        vr = np.random.default_rng(1)                                         # the same held-out points every time
        idx = va_idx[:256]
        tot, iou, n = 0.0, [], 0
        for i in range(0, len(idx), 32):
            j = idx[i:i + 32]
            f, t, pt = batch(j, train=False, r=vr)
            l, p = loss_of(f, t, pt)
            tot += float(l) * len(j)
            n += len(j)
            if a.task == "mask":
                pb, tb = p > 0, t > 0.5
                iou += ((pb & tb).sum((1, 2)).float() / (pb | tb).sum((1, 2)).clamp(min=1).float()).tolist()
        net.train()
        return tot / n, (float(np.mean(iou)) if iou else None)

    t0 = time.time()
    hist = []
    for step in range(a.steps):
        idx = rng.choice(tr_idx, size=a.batch, replace=False)
        f, t, pt = batch(idx)
        l, _ = loss_of(f, t, pt)
        opt.zero_grad(set_to_none=True)
        l.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 50 == 0:
            hist.append({"step": step, "loss": float(l.detach())})
        if step % 250 == 0 or step == a.steps - 1:
            vl, viou = validate()
            hist[-1].update(val=vl, val_iou=viou) if hist and hist[-1]["step"] == step else hist.append({"step": step, "val": vl, "val_iou": viou})
            el = time.time() - t0
            print(f"step {step}: loss {float(l.detach()):.4f}, held-out {vl:.4f}" + (f", IoU {viou:.3f}" if viou is not None else "")
                  + f", {el / 60:.1f} min, about {el / (step + 1) * (a.steps - step - 1) / 60:.0f} min left", flush=True)
            torch.save({a.task: {"cfg": cfg, "state": net.state_dict(), "step": step, "val": vl, "val_iou": viou}, "history": hist},
                       a.out)
    json.dump(hist, open(Path(a.out).with_suffix(".json"), "w"), indent=0)
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()
