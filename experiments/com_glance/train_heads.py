"""Train (or evaluate) a decoder of heads.py on DINOv3's own features of NYUv2 train squares (extract_feats.py), on the CPU.

Data: the 795 train images, 6 squares each (columns 0, 80, 160 of the 480 x 640 image, each also mirrored), with DINOv3
features at 720 px (45 x 45) and 512 px (32 x 32). The last --val train images (by index) are held out; on them the centre
square (column 80, not mirrored) is scored at the 480 px square's resolution. Each step uses one grid, alternating between
the grids of --grids, so that one head serves both.

Blend (as the teaser's decoders): with probability --blend a sample's features are blended, with a smooth random weight per
cell, towards our models' mean features per position (the 720 px model's stats_t720.pt for 45 x 45; the 512 px
model's own statistics, in every3_loop_512.pt, for 32 x 32), the target unchanged, so that regions a canvas has not seen (near its mean) decode to something smooth rather than noise.
The features are otherwise DINOv3's own.

depth: target log depth (metres; NYUv2's filled depth, area-averaged to 4G x 4G), only inside the Eigen crop (rows 45 to 470,
       columns 41 to 600 of the image); loss = L1 on log depth + 0.5 x L1 on its x and y differences at 1, 2 and 4 cells.
mask:  objects as select_objects.py's rules (not wall, floor or ceiling; at least 80% in the square; 0.5% to 40% of it) in
       every square; the prompt is the mask's centre of mass with probability --p-com, else a point inside it (half uniform,
       half weighted by the distance to the edge); loss = binary cross entropy against the cover share + soft Dice.

    W=$EXPERIMENTS_WORK/com_glance
    python train_heads.py --task depth --out $W/head_depth_nyu.pt
    python train_heads.py --task mask --init $W/teaser3d_copy/head_mask.pt --lr 3e-4 --steps 2000 --out $W/head_mask_nyu.pt
    python train_heads.py --task mask --init $W/teaser3d_copy/head_mask.pt --eval-only      # the teaser's head, held out
The features are those of $W/feats/ (extract_feats.py); the blend's statistics come from AVIT_STATS_720 and the
512 px model in AVIT_MODELS. The weights are written to --out, with the training history beside them (.json).
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

import nyu
import paths  # experiments/shared/paths.py, put on sys.path by nyu
from heads import MaskHead, MetricDepthHead, to_px

EXCLUDE = {4, 11, 21}


def smooth_weights(B, G, rng):
    """(B, G, G, 1) weights in [0, 1], smooth over about a quarter of the grid."""
    w = torch.from_numpy(rng.random((B, 1, 5, 5)).astype(np.float32))
    w = F.interpolate(w, size=(G, G), mode="bicubic", align_corners=False).clamp(0, 1)
    return w.permute(0, 2, 3, 1)


def eigen_valid():
    v = np.zeros((480, 640), bool)
    v[45:471, 41:601] = True
    return v


def grad_loss(d, v):
    """d (B, H, W) prediction minus target; v (B, H, W) bool valid: masked L1 of the x and y differences at 1, 2, 4."""
    loss = 0.0
    for s in (1, 2, 4):
        a, m = d[:, ::s, ::s], v[:, ::s, ::s].float()
        gx, mx = (a[:, :, 1:] - a[:, :, :-1]).abs(), m[:, :, 1:] * m[:, :, :-1]
        gy, my = (a[:, 1:] - a[:, :-1]).abs(), m[:, 1:] * m[:, :-1]
        loss = loss + (gx * mx).sum() / mx.sum().clamp(min=1) + (gy * my).sum() / my.sum().clamp(min=1)
    return loss / 3


def objects_of(ins_sq, area_full, rng=None):
    """[(id, cx, cy)] of a 480 px square's instance map (ids as in instances.json): select_objects.py's rules 1 to 3; the COM
    in [0, 1] of the square."""
    out = []
    ids, counts = np.unique(ins_sq[ins_sq > 0], return_counts=True)
    A = ins_sq.size
    for i, n in zip(ids, counts):
        cls, full = area_full[int(i)]
        if cls in EXCLUDE or n < 0.8 * full or not (0.005 * A <= n <= 0.40 * A):
            continue
        yy, xx = np.nonzero(ins_sq == i)
        out.append((int(i), float(xx.mean() + 0.5) / ins_sq.shape[1], float(yy.mean() + 0.5) / ins_sq.shape[0]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=("depth", "mask"), required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--init", default="")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val", type=int, default=80)
    ap.add_argument("--blend", type=float, default=0.5)
    ap.add_argument("--p-com", type=float, default=0.5)
    ap.add_argument("--grids", default="45,32")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    grids = [int(g) for g in a.grids.split(",")]
    side_of = {45: 720, 32: 512}
    fdir = paths.work("com_glance", "feats")
    feats = {g: np.load(fdir / f"train{side_of[g]}.npy", mmap_mode="r") for g in grids}
    meta = json.load(open(fdir / "train_meta.json"))
    train_ids = sorted(nyu.splits()["train"])
    held = set(train_ids[-a.val:])
    tr_s = [i for i, (k, x0, fl) in enumerate(meta) if k not in held]
    va_s = [i for i, (k, x0, fl) in enumerate(meta) if k in held and x0 == 80 and fl == 0]
    print(f"{a.task}: {len(tr_s)} training squares ({len(train_ids) - a.val} images), {len(va_s)} held-out squares; grids {grids}",
          flush=True)

    st = torch.load(nyu.stats720(), map_location="cpu", weights_only=False)
    st512 = torch.load(nyu.ckpt512(), map_location="cpu", weights_only=False)["stats"]
    mean_pos = {45: st["mean"].float().view(45, 45, 768), 32: st512["mean"].float().view(32, 32, 768)}

    imgs = sorted({k for k, _, _ in meta})
    t0 = time.time()
    DEP = {k: nyu.depth(k).astype(np.float16) for k in imgs} if a.task == "depth" else None
    INS = {k: nyu.inst(k).astype(np.uint16) for k in imgs} if a.task == "mask" else None
    EV = eigen_valid()
    print(f"loaded maps in {time.time() - t0:.0f} s", flush=True)

    def get_feats(idx, g, train=True):
        f = torch.from_numpy(np.stack([feats[g][i] for i in idx]).astype(np.float32)).view(len(idx), g, g, 768)
        if train and a.blend > 0:
            on = torch.from_numpy((rng.random(len(idx)) < a.blend).astype(np.float32))[:, None, None, None]
            w = 1 - on * smooth_weights(len(idx), g, rng)
            f = w * f + (1 - w) * mean_pos[g]
        return f

    if a.task == "depth":
        net = MetricDepthHead()
        cfg = {}
    else:
        net = MaskHead()
        cfg = {}
        info = {k: {o["id"]: (o["class"], o["area"]) for o in nyu.instances()[nyu.key(k)]} for k in imgs}
        pairs = []                                       # (sample, id, cx, cy) for every object of every square
        for i, (k, x0, fl) in enumerate(meta):
            for (oid, cx, cy) in objects_of(nyu.crop(INS[k], x0, bool(fl)), info[k]):
                pairs.append((i, oid, cx, cy))
        tr_set, va_set = set(tr_s), set(va_s)
        tr_p = [p for p in pairs if p[0] in tr_set]
        va_p = [p for p in pairs if p[0] in va_set]
        print(f"mask: {len(tr_p)} training objects, {len(va_p)} held-out objects (centre squares)", flush=True)
    if a.init:
        ck = torch.load(a.init, map_location="cpu", weights_only=False)
        net.load_state_dict(ck[a.task]["state"])
        cfg = ck[a.task].get("cfg", {})
        print("started from", a.init, flush=True)
    else:
        smp = np.concatenate([get_feats(rng.choice(tr_s, 150, replace=False), g, train=False).view(-1, 768).numpy()[::4]
                              for g in grids])
        net.mu.copy_(torch.from_numpy(smp.mean(0)))
        net.sd.copy_(torch.from_numpy(smp.std(0)).clamp(min=1e-3))
    print(f"{sum(p.numel() for p in net.parameters()) / 1e6:.2f} M parameters", flush=True)

    def depth_batch(idx, g):
        P = 4 * g
        t = torch.from_numpy(np.stack([nyu.crop(DEP[meta[i][0]], meta[i][1], bool(meta[i][2])) for i in idx]).astype(np.float32))
        v = torch.from_numpy(np.stack([nyu.crop(EV, meta[i][1], bool(meta[i][2])) for i in idx]).astype(np.float32))
        t = F.interpolate(t[:, None], size=(P, P), mode="area")[:, 0]
        v = F.interpolate(v[:, None], size=(P, P), mode="area")[:, 0] > 0.999
        return torch.log(t.clamp(min=1e-3)), v

    def pick_point(m, com, r):
        if r.random() < a.p_com:
            return com
        w = m.astype(np.float64) if r.random() < 0.5 else ndimage.distance_transform_edt(m)
        w = w.ravel() / w.sum()
        j = r.choice(w.size, p=w)
        y, x = divmod(int(j), m.shape[1])
        return ((x + r.random()) / m.shape[1], (y + r.random()) / m.shape[0])

    def mask_batch(pp, g, r):
        P = 4 * g
        ms, pts = [], []
        for (i, oid, cx, cy) in pp:
            k, x0, fl = meta[i]
            m = nyu.crop(INS[k], x0, bool(fl)) == oid
            ms.append(m)
            pts.append(pick_point(m, (cx, cy), r))
        t = F.interpolate(torch.from_numpy(np.stack(ms).astype(np.float32))[:, None], size=(P, P), mode="area")[:, 0]
        return t, torch.tensor(pts, dtype=torch.float32)

    def loss_of(g, train=True, r=None):
        if a.task == "depth":
            idx = rng.choice(tr_s, a.batch, replace=False)
            f = get_feats(idx, g, train)
            t, v = depth_batch(idx, g)
            p = net(f)
            d = p - t
            return (d.abs() * v).sum() / v.sum().clamp(min=1) + 0.5 * grad_loss(d, v)
        pp = [tr_p[j] for j in rng.choice(len(tr_p), a.batch, replace=False)]
        f = get_feats([q[0] for q in pp], g, train)
        t, pt = mask_batch(pp, g, r or rng)
        p = net(f, pt)
        bce = F.binary_cross_entropy_with_logits(p, t)
        s = torch.sigmoid(p)
        dice = 1 - (2 * (s * t).sum((1, 2)) + 1) / (s.sum((1, 2)) + t.sum((1, 2)) + 1)
        return bce + dice.mean()

    @torch.no_grad()
    def evaluate():
        """Held-out centre squares, scored at 480 px: depth AbsRel, RMSE, delta1 over the Eigen crop pixels (pooled per
        image, then averaged); mask IoU with the COM prompt (mean over objects)."""
        net.eval()
        res = {}
        for g in grids:
            if a.task == "depth":
                ab, rm, d1 = [], [], []
                for j in range(0, len(va_s), 16):
                    idx = va_s[j:j + 16]
                    p = torch.exp(to_px(net(get_feats(idx, g, False)), 480))
                    for b, i in enumerate(idx):
                        k = meta[i][0]
                        t = torch.from_numpy(nyu.crop(DEP[k]).astype(np.float32))
                        v = torch.from_numpy(nyu.crop(EV)) & (t > 0)
                        pp, tt = p[b][v], t[v]
                        ab.append(float(((pp - tt).abs() / tt).mean()))
                        rm.append(float((pp - tt).pow(2).mean().sqrt()))
                        d1.append(float((torch.maximum(pp / tt, tt / pp) < 1.25).float().mean()))
                res[g] = {"absrel": float(np.mean(ab)), "rmse": float(np.mean(rm)), "delta1": float(np.mean(d1))}
            else:
                ious, ious_out = [], []
                for j in range(0, len(va_p), 32):
                    pp = va_p[j:j + 32]
                    f = get_feats([q[0] for q in pp], g, False)
                    pt = torch.tensor([[q[2], q[3]] for q in pp], dtype=torch.float32)
                    lo = to_px(net(f, pt), 480)
                    for b, (i, oid, cx, cy) in enumerate(pp):
                        m = torch.from_numpy(nyu.crop(INS[meta[i][0]]) == oid)
                        pb = lo[b] > 0
                        iou = float((pb & m).sum()) / max(1, float((pb | m).sum()))
                        ious.append(iou)
                        if not m[min(479, int(cy * 480)), min(479, int(cx * 480))]:
                            ious_out.append(iou)
                res[g] = {"iou": float(np.mean(ious)), "n": len(ious), "iou_com_outside": float(np.mean(ious_out)) if ious_out else None,
                          "n_com_outside": len(ious_out)}
        net.train()
        return res

    if a.eval_only:
        r = evaluate()
        print(json.dumps(r, indent=1), flush=True)
        if a.out:
            json.dump(r, open(a.out, "w"), indent=1)
        return

    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
    warm = 200 if not a.init else 50
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * s / a.steps)))
    hist = [{"step": 0, "val": evaluate()}]
    print("step 0 held-out", json.dumps(hist[0]["val"]), flush=True)
    t0 = time.time()
    run = 0.0
    for step in range(1, a.steps + 1):
        g = grids[step % len(grids)]
        l = loss_of(g)
        opt.zero_grad(set_to_none=True)
        l.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        run = 0.98 * run + 0.02 * float(l.detach()) if step > 1 else float(l.detach())
        if step % 100 == 0:
            el = time.time() - t0
            print(f"step {step}: loss {run:.4f}, {el / 60:.1f} min, about {el / step * (a.steps - step) / 60:.0f} min left", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            v = evaluate()
            hist.append({"step": step, "loss": run, "val": v})
            print(f"step {step} held-out", json.dumps(v), flush=True)
            torch.save({a.task: {"cfg": cfg, "state": net.state_dict(), "step": step, "val": v, "args": vars(a)}, "history": hist},
                       a.out)
    json.dump(hist, open(a.out.replace(".pt", ".json"), "w"), indent=1)
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()
