"""Single-glimpse object benchmark: mask IoU and depth AbsRel by object size (share of the 480 px square: small 0.5 to 2%,
medium 2 to 8%, large 8 to 40%) and for the objects whose COM lies outside the mask, one marker per method and bin with its
95% bootstrap interval over objects (500 resamples, seed 0), in the paper's style (figs/style.py, shared/paperstyle.py: x and y axes, no grid, an arrow for which way is better).
DINOv3-B on the whole 512 px scene is a dashed grey segment across each bin.

Only the 512 px methods (the headline comparison; ours = every3_loop_512 at 1 pass a glimpse, NYUv2 mask head) and SAM
ViT-H are shown, to keep the plot readable; every number is in results/summary.json and results/table.md (the 720 px model:
appendix only).

Reads the per-object results, $EXPERIMENTS_WORK/com_glance/results/*.jsonl (not kept in the repository), and
../objects_test.json. Needs matplotlib and seaborn:
    python figs/by_size.py [--out-dir DIR]   (writes .pdf and .png beside it, or in DIR)
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from style import COLOUR, NAME, handle, point, ps  # noqa: E402  (sets the paper style)
import paths  # noqa: E402  (experiments/shared/, put on sys.path by style)

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--out-dir", type=Path, default=HERE, help="folder for the .pdf and .png (default: beside this script)")
OUT = ap.parse_args().out_dir

SHOW = ["ours512", "canvit_full", "canvit128", "canvit256", "canvit_full+128", "stt512", "sam_vit_h"]
BINS = [("small\n0.5-2%", lambda o: o["area_frac"] < 0.02), ("medium\n2-8%", lambda o: 0.02 <= o["area_frac"] < 0.08),
        ("large\n8-40%", lambda o: o["area_frac"] >= 0.08), ("COM outside\nthe mask", lambda o: not o["com_inside"])]
objs = json.load(open(HERE.parent / "objects_test.json"))
res = {}
for f in sorted(glob.glob(str(paths.work("com_glance", "results") / "*.jsonl"))):
    for line in open(f):
        r = json.loads(line)
        if r["method"] in SHOW + ["dino512"]:
            res.setdefault(r["method"], {})[r["obj"]] = r          # a repeated (method, object) keeps the last, as summarise.py
rng = np.random.default_rng(0)


def mean_ci(v):
    b = rng.choice(v, size=(500, len(v)), replace=True).mean(1)
    return v.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


fig, axes = plt.subplots(1, 2, figsize=(ps.TWO_COL, 2.05))
for ax, col, title, ylab in ((axes[0], "iou", "Segmentation", "Mask IoU"),
                             (axes[1], "absrel", "Depth in the object", "AbsRel")):
    ms = [m for m in SHOW if col in next(iter(res[m].values()))]
    w = 0.78
    off = np.linspace(-w / 2, w / 2, len(ms))
    for b, (bname, sel) in enumerate(BINS):
        ids = [i for i, o in enumerate(objs) if sel(o)]
        for k, m in enumerate(ms):
            mu, lo, hi = mean_ci(np.array([res[m][i][col] for i in ids]))
            ax.plot([b + off[k]] * 2, [lo, hi], color=COLOUR[m], lw=0.8, zorder=2)
            ax.plot([b + off[k]], [mu], zorder=3, **point(m))
        dmu = np.mean([res["dino512"][i][col] for i in ids])
        ax.plot([b - w / 2 - 0.06, b + w / 2 + 0.06], [dmu, dmu], color="0.3", ls="--", lw=0.9, zorder=1)
    ax.set_xticks(range(len(BINS)))
    ax.set_xticklabels([n for n, _ in BINS])
    ax.set_xlim(-0.6, len(BINS) - 0.4)
    ps.finish(ax, title, None, ylab)
    if col == "iou":                                   # the arrows sit where no marker, bar or label is (checked by eye)
        ps.better(ax, "higher", loc="right", span=(0.45, 0.8))
    else:
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.22 * (hi - lo))         # headroom above the CanViT 128 px bars for the arrow
        ps.better(ax, "lower", loc="right", span=(0.99, 0.80))
hs = [handle(m) for m in SHOW] + [ps.handle("dinov3_line")]
ls = [NAME[m] for m in SHOW] + ["DINOv3-B, whole scene (215 GFLOPs)"]
fig.tight_layout(w_pad=1.5)
ps.legend(fig, hs, ls, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=3, handlelength=1.2, labelspacing=0.35,
          columnspacing=1.2)
ps.save(fig, OUT / Path(__file__).stem)
print("wrote", OUT / f"{Path(__file__).stem}.pdf")
