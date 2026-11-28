"""Qualitative examples of the single-glimpse object benchmark (NYUv2 test). Two rows per object:
  top:    the image with the glimpse (cross: the COM; blue squares: our glimpse's 64, 128 and 384 px levels in the 512 px scene;
          dashed and dotted squares: CanViT-B's 128 px and 256 px glimpses, moved inside the scene at its edges), then the mask
          of each method over the image (the ground truth's outline in white), with its IoU;
  bottom: the depth map of each feature method on the whole square, one colour map and one range per row (the ground truth's
          2nd to 98th percentile), with the object's outline and its AbsRel inside the object. STT and SAM give no depth.
Columns: image, ground truth, ours (every3_loop_512 at 1 pass a glimpse), CanViT-B full
view, CanViT-B 128 px and 256 px glimpses at the COM, STT-B (512 px scene), SAM ViT-H, DINOv3-B (512 px). The 720 px model is
not shown (appendix only).

The objects: examples.json (pick_examples.py: a stated random rule, not chosen by result). Predictions, in
$EXPERIMENTS_WORK/com_glance/ (not kept in the repository): preds/obj*.npz (bench.py --save-preds), preds_ours1/obj*.npz (ours
at 1 pass) and preds_sam/obj*.npz (run_sam.py --save-preds); numbers from its results/*.jsonl. Images from NYUV2_DIR.
Needs matplotlib, seaborn and scipy: python figs/qualitative.py [--out-dir DIR]
(writes .pdf and .png beside it, or in DIR). Plain matplotlib imshow in the paper's style (figs/style.py, shared/paperstyle.py: the
Times-like font, 7 pt labels, the methods' Paired colours for the glimpse boxes and the marker above each column; every mask
is filled in our colour, for comparability). PDF and PNG at 300 dpi (ps.save).
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from scipy import ndimage

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import nyu  # noqa: E402
import paths  # noqa: E402  (experiments/shared/, put on sys.path by nyu)
from style import COLOUR, point, ps  # noqa: E402  (sets the paper style; the colours below are the methods' own)

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--out-dir", type=Path, default=HERE, help="folder for the .pdf and .png (default: beside this script)")
OUT = ap.parse_args().out_dir
WORK = paths.work("com_glance")                              # the saved predictions and the per-object results

COLS = [("ours512", "Ours\n1 glimpse at COM"), ("canvit_full", "CanViT-B\nfull view"),
        ("canvit128", "CanViT-B\n128 px at COM"), ("canvit256", "CanViT-B\n256 px at COM"), ("stt512", "STT-B\nat COM"),
        ("sam_vit_h", "SAM ViT-H\nat COM"), ("dino512", "DINOv3-B\nwhole scene")]
MASK_COL = np.array(COLOUR["ours512"])                      # every mask in one colour (our colour), for comparability
FS = 7                                                      # every label 7 pt (paper style)
CMAP = "turbo"

ex = json.load(open(HERE / "examples.json"))["objects"]
objs = json.load(open(ROOT / "objects_test.json"))
res = {}
for f in glob.glob(str(WORK / "results/*.jsonl")):
    for line in open(f):
        r = json.loads(line)
        if r["obj"] in ex:
            res[(r["obj"], r["method"])] = r


def outline(m):
    return m ^ ndimage.binary_erosion(m, iterations=2)


def overlay(img, m, gt):
    out = img.astype(np.float32) / 255 * 0.55 + 0.45 * 0.5
    out[m] = 0.45 * out[m] + 0.55 * MASK_COL
    out[outline(gt)] = 1.0
    return out


nr, nc = 2 * len(ex), 2 + len(COLS)
fig, axes = plt.subplots(nr, nc, figsize=(6.9, 6.9 * nr / nc * 1.0 + 0.2))
for r, i in enumerate(ex):
    o = objs[i]
    k = o["image"]
    img = nyu.crop(nyu.rgb(k))
    gt = nyu.crop(nyu.inst(k)) == o["id"]
    dep = nyu.crop(nyu.depth(k))
    lo, hi = np.percentile(dep, 2), np.percentile(dep, 98)
    P = dict(np.load(WORK / f"preds/obj{i:05d}.npz"))
    P.update(dict(np.load(WORK / f"preds_ours1/obj{i:05d}.npz")))          # ours512 at 1 pass
    sam_f = WORK / f"preds_sam/obj{i:05d}_sam_vit_h.npz"
    if sam_f.exists():
        P.update(dict(np.load(sam_f)))
    a0, a1 = axes[2 * r], axes[2 * r + 1]
    cx, cy = o["com"]
    a0[0].imshow(img)
    sc = 480 / 512
    for s in (64, 128, 384):
        a0[0].add_patch(Rectangle((cx - s * sc / 2, cy - s * sc / 2), s * sc, s * sc, fill=False, ec=COLOUR["ours512"],
                                  lw=0.8, clip_on=True))
    if "corner_canvit128" in P:
        x0, y0 = P["corner_canvit128"] * sc
        a0[0].add_patch(Rectangle((x0, y0), 128 * sc, 128 * sc, fill=False, ec=COLOUR["canvit128"], lw=0.9, ls="--"))
    if "corner_canvit256" in P:
        x0, y0 = P["corner_canvit256"] * sc
        a0[0].add_patch(Rectangle((x0, y0), 256 * sc, 256 * sc, fill=False, ec=COLOUR["canvit256"], lw=0.9, ls=":"))
    a0[0].plot([cx], [cy], marker="+", color="yellow" if o["com_inside"] else "red", markersize=6, mew=1.2)
    a0[0].set_xlim(-0.5, 479.5)
    a0[0].set_ylim(479.5, -0.5)
    a1[0].axis("off")
    a1[0].text(0.04, 0.5, f"{o['name']}\narea {100 * o['area_frac']:.1f}%\nCOM {'inside' if o['com_inside'] else 'outside'}\n"
               f"object {i}", fontsize=FS, va="center", ha="left", transform=a1[0].transAxes, linespacing=1.3)
    a0[1].imshow(overlay(img, gt, gt))
    a1[1].imshow(dep, cmap=CMAP, vmin=lo, vmax=hi)
    a1[1].contour(gt, levels=[0.5], colors="white", linewidths=0.5)
    for c, (m, name) in enumerate(COLS, 2):
        pm = P.get(f"mask_{m}")
        if pm is not None:
            a0[c].imshow(overlay(img, pm.astype(bool), gt))
            a0[c].text(0.03, 0.04, f"IoU {res[(i, m)]['iou']:.2f}", color="white", fontsize=FS, transform=a0[c].transAxes,
                       bbox=dict(fc="black", alpha=0.55, pad=0.6, lw=0))
        pd = P.get(f"depth_{m}")
        if pd is not None:
            a1[c].imshow(pd.astype(np.float32), cmap=CMAP, vmin=lo, vmax=hi)
            a1[c].contour(gt, levels=[0.5], colors="white", linewidths=0.5)
            a1[c].text(0.03, 0.04, f"AbsRel {res[(i, m)]['absrel']:.2f}", color="white", fontsize=FS,
                       transform=a1[c].transAxes, bbox=dict(fc="black", alpha=0.55, pad=0.6, lw=0))
        else:
            a1[c].set_facecolor("0.95")
            a1[c].text(0.5, 0.5, "no depth", ha="center", va="center", fontsize=FS, color="0.5", transform=a1[c].transAxes)
    if r == 0:
        for c, t in enumerate(["Image, glimpse\n(COM: cross)", "Ground\ntruth"] + [n for _, n in COLS]):
            a0[c].set_title(t, fontsize=FS, pad=2, linespacing=1.15)
        for c, (m, _) in enumerate(COLS, 2):                # the method's marker above its column, as in the plots
            a0[c].plot([0.5], [1.36], transform=a0[c].transAxes, clip_on=False, **point(m, markersize=5))
for ax in axes.ravel():
    ax.grid(False)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
fig.subplots_adjust(left=0.005, right=0.995, top=0.95, bottom=0.005, wspace=0.03, hspace=0.03)
ps.save(fig, OUT / Path(__file__).stem)
print("wrote", OUT / f"{Path(__file__).stem}.pdf")
