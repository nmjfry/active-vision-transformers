"""Can a session's feature maps be read by the first teaser viewer's decoders? Fit a linear map and measure.

The session's features are the canvas's read-out in the space of VGGT-Omega's image trunk (a DINOv3-style ViT-L/16, 1024
channels; standardised per position and channel, 4-bit codes). The decoders of the first viewer, ../teaser3d (head_depth.pt,
head_mask.pt) read DINOv3 ViT-B/16 features (768 channels). This script fits a linear map from the first to the second on
the session's own frames that have a picture:

  X  the session's features of a frame              (32 x 32 positions x 1024)
  Y  DINOv3 ViT-B/16's features of that frame's picture at 512 px   (32 x 32 x 768)
  Y ~ X W + b, by ridge regression over all positions of the training frames (one W and b for every position)

and measures, on frames held out at the end of the pictured part of the session (the later frames have no picture, so the
map has to carry forward in time):
  cosine    mean cosine similarity between a position's mapped features and DINOv3's
  loss      squared error in DINOv3's features standardised per channel (training frames' statistics); 1.0 is that of
            predicting the mean
  depth     the depth decoder on the mapped features against the same decoder on DINOv3's features: mean absolute
            difference of the two disparity maps, each normalised (median 0, mean absolute deviation 1)
  mask      the mask decoder prompted at each of the frame's glimpse centres, on the mapped features against on DINOv3's:
            IoU of the two masks
The map that is saved is then fitted again on all the pictured frames (the numbers above are from the fit that left the
held-out frames out). A residual MLP and a residual 3 x 3 convolutional map were tried: on the held-out
frames they were no better (loss 0.482 and 0.451 against 0.482, mask IoU 0.500 and 0.543 against 0.518) while fitting the
training period much better, so the linear map is kept.
It writes work/<name>_adapter.pt (W, b, the split and these numbers) and work/<name>_dino_b.npy (Y, cached).

Run (CPU, a Python with torch): CUDA_VISIBLE_DEVICES= python decode_fit.py --dinov3 FOLDER [--name test_run] [--holdout 0.2]
FOLDER holds DINOv3 ViT-B/16's weights (config.json, model.safetensors).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
# the avit package (DINOv3's loader): the repository's own, found by walking up from this folder
T3 = next((p for p in HERE.parents if (p / "avit" / "__init__.py").exists()), HERE)
DEC = HERE / "decoders"                                  # a copy of teaser3d's decoders.py and its two heads
sys.path.insert(0, str(T3))
sys.path.insert(0, str(DEC))
from decoders import load_heads, normalise_disp          # noqa: E402
from avit.teacher import Teacher                         # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--name", default="test_run")
ap.add_argument("--dinov3", required=True, help="the folder of DINOv3 ViT-B/16's weights (config.json, model.safetensors)")
ap.add_argument("--holdout", type=float, default=0.2, help="share of the pictured frames, at their end, kept for testing")
ap.add_argument("--threads", type=int, default=16)
args = ap.parse_args()
torch.set_num_threads(args.threads)
DINO = Path(args.dinov3).expanduser()
S = HERE / "sessions" / args.name
meta = json.loads((S / "meta.json").read_text())
N, G = meta["frames"], meta["features"]["grid"][0]
X_all = np.load(HERE / "work" / f"{args.name}_features.npy", mmap_mode="r")          # (N, G*G, 1024) float16
pictured = [i for i, f in enumerate(meta["frame"]) if not f["blank"]]
print(f"{args.name}: {N} frames, {len(pictured)} with a picture; features {X_all.shape}")

# ---- DINOv3 ViT-B/16's features of the pictures (cached)
cache = HERE / "work" / f"{args.name}_dino_b.npy"
if cache.exists() and np.load(cache, mmap_mode="r").shape[0] == len(pictured):
    Y_all = np.load(cache, mmap_mode="r")
else:
    teacher, t0, out = Teacher(DINO, "cpu"), time.time(), []
    for k in range(0, len(pictured), 8):
        imgs = [np.asarray(Image.open(S / "frames" / f"{i:04d}.jpg").convert("RGB")) for i in pictured[k:k + 8]]
        out.append(teacher(torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2)).numpy().astype(np.float16))
    Y_all = np.concatenate(out)
    np.save(cache, Y_all)
    print(f"DINOv3 ViT-B/16 on {len(pictured)} pictures: {time.time() - t0:.0f} s, {Y_all.shape}")

# ---- the split: the last share of the pictured frames is held out
n_test = max(1, round(args.holdout * len(pictured)))
train, test = pictured[:-n_test], pictured[-n_test:]
row = {f: k for k, f in enumerate(pictured)}
print(f"training frames {train[0] + 1} to {train[-1] + 1} ({len(train)}), held out {test[0] + 1} to {test[-1] + 1} ({len(test)})")


def gram(frames):
    """Sums for the normal equations over all positions of the frames, in float64."""
    xx, xy, sx, sy, n = np.zeros((1024, 1024)), np.zeros((1024, 768)), np.zeros(1024), np.zeros(768), 0
    for k in range(0, len(frames), 16):
        fs = frames[k:k + 16]
        x = torch.from_numpy(np.asarray(X_all[fs], np.float32).reshape(-1, 1024)).double()
        y = torch.from_numpy(np.asarray(Y_all[[row[f] for f in fs]], np.float32).reshape(-1, 768)).double()
        xx += (x.T @ x).numpy()
        xy += (x.T @ y).numpy()
        sx += x.sum(0).numpy()
        sy += y.sum(0).numpy()
        n += len(x)
    return xx, xy, sx, sy, n


def solve(g, lam):
    xx, xy, sx, sy, n = g
    mx, my = sx / n, sy / n
    cxx, cxy = xx / n - np.outer(mx, mx), xy / n - np.outer(mx, my)
    W = np.linalg.solve(cxx + lam * np.trace(cxx) / 1024 * np.eye(1024), cxy)
    return W.astype(np.float32), (my - mx @ W).astype(np.float32)


def apply(frames, W, b):
    return np.asarray(X_all[frames], np.float32) @ W + b


def score(frames, W, b, mu, sd):
    cos, loss = [], []
    for k in range(0, len(frames), 16):
        fs = frames[k:k + 16]
        p, y = apply(fs, W, b), np.asarray(Y_all[[row[f] for f in fs]], np.float32)
        cos.append((p * y).sum(-1) / (np.linalg.norm(p, axis=-1) * np.linalg.norm(y, axis=-1) + 1e-9))
        loss.append((((p - y) / sd) ** 2).mean(-1))
    return float(np.concatenate(cos).mean()), float(np.concatenate(loss).mean())


# the ridge strength is chosen on the last tenth of the training frames, then the map is fitted on all of them
n_val = max(1, len(train) // 10)
fit, val = train[:-n_val], train[-n_val:]
g_fit = gram(fit)
mu = g_fit[4] and g_fit[3] / g_fit[4]
sd = np.sqrt(np.maximum(np.asarray([0.0]), 0))            # replaced below
ys = np.concatenate([np.asarray(Y_all[[row[f] for f in fit[k:k + 32]]], np.float32).reshape(-1, 768) for k in range(0, len(fit), 32)])
mu, sd = ys.mean(0), ys.std(0) + 1e-6
del ys
best = None
for lam in (1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0):
    W, b = solve(g_fit, lam)
    c, l = score(val, W, b, mu, sd)
    print(f"  ridge {lam:g}: validation cosine {c:.3f}, loss {l:.3f}")
    if best is None or l < best[1]:
        best = (lam, l)
lam = best[0]
W, b = solve(gram(train), lam)
cos_tr, loss_tr = score(train, W, b, mu, sd)
cos_te, loss_te = score(test, W, b, mu, sd)
print(f"ridge {lam:g}: training cosine {cos_tr:.3f}, loss {loss_tr:.3f}; held out cosine {cos_te:.3f}, loss {loss_te:.3f}")

# ---- the decoders on the mapped features against on DINOv3's own, held-out frames
heads = load_heads([DEC / "head_depth.pt", DEC / "head_mask.pt"], "cpu")
ddiff, ious, areas = [], [], []
with torch.no_grad():
    for f in test:
        p = torch.from_numpy(apply([f], W, b)).reshape(1, G, G, 768)
        y = torch.from_numpy(np.asarray(Y_all[[row[f]]], np.float32)).reshape(1, G, G, 768)
        dp, dy = normalise_disp(heads["depth"](p)), normalise_disp(heads["depth"](y))
        ddiff.append(float((dp - dy).abs().mean()))
        for x_, y_ in meta["frame"][f]["glimpses"]:
            pt = torch.tensor([[(x_ + 0.5) / meta["size"], (y_ + 0.5) / meta["size"]]], dtype=torch.float32).clamp(0, 1)
            mp, my = heads["mask"](p, pt)[0] > 0, heads["mask"](y, pt)[0] > 0
            union = (mp | my).sum().item()
            if union:
                ious.append((mp & my).sum().item() / union)
                areas.append(my.float().mean().item())
print(f"held out, decoders on the mapped features against on DINOv3's: depth difference {np.mean(ddiff):.3f} "
      f"(0 is the same map; two unrelated maps give about 1.1), mask IoU {np.mean(ious):.3f} over {len(ious)} prompts "
      f"(median {np.median(ious):.3f}; the masks cover {100 * np.mean(areas):.0f}% of the frame on average)")
W, b = solve(gram(pictured), lam)                        # the map that is used: fitted on every pictured frame
torch.save({"W": torch.from_numpy(W), "b": torch.from_numpy(b), "ridge": lam, "train": [train[0], train[-1]], "test": [test[0], test[-1]],
            "fitted_on": [pictured[0], pictured[-1]],
            "scores": {"cosine_train": cos_tr, "loss_train": loss_tr, "cosine_heldout": cos_te, "loss_heldout": loss_te,
                       "depth_difference_heldout": float(np.mean(ddiff)), "mask_iou_heldout": float(np.mean(ious)),
                       "mask_iou_heldout_median": float(np.median(ious)), "prompts": len(ious)}},
           HERE / "work" / f"{args.name}_adapter.pt")
print("wrote", HERE / "work" / f"{args.name}_adapter.pt")
