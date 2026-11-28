"""Decode every frame's feature map into depth and glimpse-prompted masks, for the viewer.

A frame's features (the canvas's read-out in the space of VGGT-Omega's image trunk) are mapped linearly to DINOv3 ViT-B/16's
feature space (decode_fit.py: the map fitted on this session's pictured frames) and read by the first teaser viewer's two
decoders (decoders/: head_depth.pt, relative disparity; head_mask.pt, the mask of the object at a point). Written to
sessions/<name>/:
  depth_dec.bin   uint8, frames x P x P (P = 4 x the feature grid): the decoded disparity of each frame, normalised (median
                  0, mean absolute deviation 1) and cut to -3..3 (0 -> 0, 255 -> nearest)
  masks_gl.bin    uint8, frames x G x P x P: for each of a frame's glimpse centres, the decoded mask's probability x 255
                  (zeros where a frame has fewer glimpses than the most, G)
  decode.json     the sizes, how the map did on held-out frames (decode_fit.py), and how the decoded depth agrees with the
                  tracker's own depth of each frame (below)
The agreement with the tracker: for each frame, Spearman's rank correlation between the decoded disparity and 1 / depth of the
frame's own points (the recording's, from VGGT-Omega) at the cells that have a point. It can be computed for every frame,
with or without a picture, so it shows whether the decoding holds up on the frames the map was not fitted on.

Run (CPU, a Python with torch): CUDA_VISIBLE_DEVICES= python decode_session.py [--name test_run]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "decoders"))
from decoders import load_heads, normalise_disp          # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--name", default="test_run")
ap.add_argument("--threads", type=int, default=16)
args = ap.parse_args()
torch.set_num_threads(args.threads)
S = HERE / "sessions" / args.name
meta = json.loads((S / "meta.json").read_text())
N, G, SZ = meta["frames"], meta["features"]["grid"][0], meta["size"]
P, STEP = 4 * G, meta.get("point_step", 4)
X = np.load(HERE / "work" / f"{args.name}_features.npy", mmap_mode="r")
ad = torch.load(HERE / "work" / f"{args.name}_adapter.pt")
W, b = ad["W"], ad["b"]
heads = load_heads([HERE / "decoders" / "head_depth.pt", HERE / "decoders" / "head_mask.pt"], "cpu")
max_gl = max(len(f["glimpses"]) for f in meta["frame"])
depth = np.zeros((N, P, P), np.uint8)
masks = np.zeros((N, max_gl, P, P), np.uint8)
lo, hi = np.array(meta["box_min"]), np.array(meta["box_max"])
per = {2: 11, 3: 14}.get(meta.get("point_format"), 9)        # bytes a point in the viewer's point files


def rank(a):
    r = np.empty(len(a))
    r[np.argsort(a)] = np.arange(len(a))
    return r


def tracker_disparity(i):
    """1 / depth of frame i's points on the P x P grid (NaN where there is no point), from the viewer's point files."""
    c, f = i // meta["live_chunk"], meta["frame"][i]
    fs = range(c * meta["live_chunk"], min(N, (c + 1) * meta["live_chunk"]))
    counts = [meta["frame"][j]["points"] for j in fs]
    raw = (S / "live" / f"{c:03d}.bin").read_bytes()
    assert len(raw) == sum(counts) * per
    o, n = sum(counts[:i - fs[0]]), counts[i - fs[0]]
    p = np.frombuffer(raw, np.uint16, n * 3, o * 6).reshape(-1, 3) / 65535 * (hi - lo) + lo
    R, t, K = np.array(f["R"]).reshape(3, 3), np.array(f["t"]), f["K"]
    pc = (p - t) @ R
    gx = np.floor((K[0] * pc[:, 0] / pc[:, 2] + K[2]) / STEP).astype(int)
    gy = np.floor((K[1] * pc[:, 1] / pc[:, 2] + K[3]) / STEP).astype(int)
    ok = (pc[:, 2] > 0) & (gx >= 0) & (gx < SZ // STEP) & (gy >= 0) & (gy < SZ // STEP)
    d = np.full((SZ // STEP, SZ // STEP), np.nan)
    d[gy[ok], gx[ok]] = 1.0 / pc[ok, 2]
    return d


t0, rho = time.time(), np.zeros(N)
with torch.no_grad():
    for i in range(N):
        f = (torch.from_numpy(np.asarray(X[i], np.float32)) @ W + b).reshape(1, G, G, 768)
        d = normalise_disp(heads["depth"](f))[0]
        depth[i] = ((d.clamp(-3, 3) + 3) / 6 * 255).round().numpy().astype(np.uint8)
        for k, (x, y) in enumerate(meta["frame"][i]["glimpses"]):
            pt = torch.tensor([[(x + 0.5) / SZ, (y + 0.5) / SZ]], dtype=torch.float32).clamp(0, 1)
            masks[i, k] = (torch.sigmoid(heads["mask"](f, pt)[0]) * 255).round().numpy().astype(np.uint8)
        td = tracker_disparity(i)
        if td.shape == (P, P):
            ok = ~np.isnan(td)
            rho[i] = np.corrcoef(rank(d.numpy()[ok]), rank(td[ok]))[0, 1] if ok.sum() > 50 else np.nan
        else:
            rho[i] = np.nan
(S / "depth_dec.bin").write_bytes(depth.tobytes())
(S / "masks_gl.bin").write_bytes(masks.tobytes())
blank = np.array([f["blank"] for f in meta["frame"]])
fit = np.zeros(N, bool)                                  # the frames the map in use was fitted on: all the pictured ones
fit[ad["fitted_on"][0]:ad["fitted_on"][1] + 1] = True
groups = {"frames_the_map_was_fitted_on": fit & ~blank, "frames_without_a_picture": blank}
agree = {k: (round(float(np.nanmedian(rho[m])), 3) if m.any() else None) for k, m in groups.items()}
cover = [float((masks[i, k] > 127).mean()) for i in range(N) for k in range(len(meta["frame"][i]["glimpses"]))]
info = {"grid": P, "max_glimpses": max_gl, "made": time.strftime("%Y-%m-%d"), "stamp": int(time.time()),
        "map": {"kind": "linear, 1024 to 768 channels, one for all positions", "ridge": ad["ridge"],
                "evaluated": {"fitted_on_frames": [ad["train"][0] + 1, ad["train"][1] + 1], "held_out_frames": [ad["test"][0] + 1, ad["test"][1] + 1], **ad["scores"]},
                "used": {"fitted_on_frames": [ad["fitted_on"][0] + 1, ad["fitted_on"][1] + 1]}},
        "depth_vs_tracker_spearman": agree, "glimpse_mask_cover_median": round(float(np.median(cover)), 4)}
(S / "decode.json").write_text(json.dumps(info, indent=1))
print(f"{N} frames decoded in {time.time() - t0:.0f} s; decoded depth against the tracker's (Spearman, median over frames): {agree}; "
      f"a glimpse's mask covers {100 * np.median(cover):.1f}% of the frame in the median")
