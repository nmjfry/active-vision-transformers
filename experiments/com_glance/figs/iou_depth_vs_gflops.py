"""Single-glimpse object benchmark (NYUv2 test, the 5,507 objects of objects_test.json): the mean mask IoU of the object and
the mean depth AbsRel inside the object's mask against GFLOPs (log axis), one marker per method, in the paper's style
(figs/style.py, shared/paperstyle.py: x and y axes, no grid, an arrow for which way is better). DINOv3-B on the whole 512 px scene is the dashed grey reference line, its GFLOPs in
the legend. A thin bar in the method's colour is the standard error over objects (at most 0.004; mostly hidden by the
marker).

Ours is every3_loop_512 at 1 pass a glimpse; the 720 px model is not shown (appendix
table). GFLOPs are the method's own: our glimpse (encoder, 1 pass and read-out; the mean over the objects' COM glimpses, since
a glimpse's cost depends on where it lands), CanViT-B's glimpses and read-out, STT-B's model, SAM's image encoder in full plus
one prompt. The shared decoders (mask and depth heads, the same for every feature method) are not included. STT and SAM
give masks only, so they are absent from the depth panel. The mask head is head_mask_nyu.pt (the teaser-head rows are in
the tables only).

Reads ../results/summary.json. Needs matplotlib and seaborn:
    python figs/iou_depth_vs_gflops.py [--out-dir DIR]   (writes .pdf and .png beside it, or in DIR)
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from style import COLOUR, METHODS, NAME, handle, point, ps  # noqa: E402  (sets the paper style)

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--out-dir", type=Path, default=HERE, help="folder for the .pdf and .png (default: beside this script)")
OUT = ap.parse_args().out_dir

S = json.load(open(HERE.parent / "results/summary.json"))["methods"]
SHOW = [m for m in METHODS if m != "dino512" and m in S and S[m].get("gflops") is not None]
dino = S["dino512"]

fig, axes = plt.subplots(1, 2, figsize=(ps.TWO_COL, 2.05))
for ax, col, title, ylab in ((axes[0], "iou", "Segmentation", "Mask IoU"),
                             (axes[1], "absrel", "Depth in the object", "AbsRel")):
    for m in SHOW:
        s = S[m]
        if s.get(col) is None:
            continue
        ax.errorbar([s["gflops"]], [s[col]], yerr=[s.get(col + "_se") or 0.0], fmt="none", ecolor=COLOUR[m],
                    elinewidth=0.6, capsize=0, zorder=2)
        ax.plot([s["gflops"]], [s[col]], zorder=3, **point(m))
    ps.reference(ax, dino[col], zorder=1)
    ax.set_xscale("log")
    ax.set_xticks([10, 30, 100, 300, 1000, 3000, 10000])
    ax.set_xticklabels(["10", "30", "100", "300", "1k", "3k", "10k"])
    ax.minorticks_off()
    ax.set_xlim(9, 10000)
    ax.margins(y=0.08)
    ps.finish(ax, title, "GFLOPs (decoders not included)", ylab)
    if col == "iou":                                   # the arrows sit where no marker, bar or label is (checked by eye)
        ps.better(ax, "higher", loc="right", span=(0.08, 0.36))
    else:
        ps.better(ax, "lower", loc="right", span=(0.95, 0.66))
hs = [handle(m) for m in SHOW] + [ps.handle("dinov3_line")]
ls = [NAME[m] for m in SHOW] + [f"DINOv3-B, whole scene ({dino['gflops']:.0f} GFLOPs)"]
fig.tight_layout(w_pad=1.5)
ps.legend(fig, hs, ls, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=3, handlelength=1.2, labelspacing=0.35,
          columnspacing=1.2)
ps.save(fig, OUT / Path(__file__).stem)
print("wrote", OUT / f"{Path(__file__).stem}.pdf")
