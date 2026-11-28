"""Bar charts of the single-glimpse object benchmark by object size (the by-size plot with many points is
hard to read).

Two figures, both from the per-object results in $EXPERIMENTS_WORK/com_glance/results/*.jsonl (not kept in the repository)
and the object sizes in ../objects_test.json:
  by_size_geomean   one bar per method: the geometric mean, over the three size bins, of the bin's mean score
                    (small 0.5-2 %, medium 2-8 %, large 8-40 % of the square). Each bin counts equally, whatever its number
                    of objects (2,824 / 1,832 / 851). Segmentation (mask IoU, all methods) and depth (AbsRel, the
                    feature methods). DINOv3 on the whole scene is the dashed line.
  by_size_geomean_seg_no_canvit  the same, without CanViT-B in the segmentation panel (depth unchanged).
  by_size_bars      grouped bars: small, medium, large and the geometric mean, one bar per method in each group.
Error bars: 95 % bootstrap intervals (1,000 resamples of the objects within each bin, seed 0).
Bars start at zero; the value is written on each bar in the geomean figure.
    python figs/by_size_bars.py [--out-dir DIR]   (from com_glance/; writes by_size_geomean.{pdf,png} and by_size_bars.{pdf,png}
beside it, or in DIR, and ../results/by_size_geomean.json; needs matplotlib and seaborn)"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import style as S
import paths  # experiments/shared/paths.py, put on sys.path by style
ps = S.ps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--out-dir", type=Path, default=HERE, help="folder for the .pdf and .png (default: beside this script)")
OUT = ap.parse_args().out_dir
RESULTS = paths.work("com_glance", "results")             # the per-object results
FILES = ["main.jsonl", "ours512_p1.jsonl", "canvit2.jsonl", "sam.jsonl", "sam2.jsonl"]
SEG = ["ours512", "canvit_full", "canvit128", "canvit256", "canvit_full+128", "stt512", "sam_vit_h", "sam2.1_tiny"]
DEP = ["ours512", "canvit_full", "canvit128", "canvit256", "canvit_full+128"]
SHORT = {"ours512": "Ours", "canvit_full": "CanViT\nfull view", "canvit128": "CanViT\n128 px", "canvit256": "CanViT\n256 px",
         "canvit_full+128": "CanViT\n2 glimpses", "stt512": "STT-B", "sam_vit_h": "SAM\nViT-H", "sam2.1_tiny": "SAM 2.1\ntiny"}
BINS = [("Small", 0.005, 0.02), ("Medium", 0.02, 0.08), ("Large", 0.08, 0.4001)]
B = 1000

objs = json.load(open(ROOT / "objects_test.json"))
af = np.array([o["area_frac"] for o in objs])
bins = [np.where((af >= lo) & (af < hi))[0] for _, lo, hi in BINS]
assert sum(len(b) for b in bins) == len(objs), [len(b) for b in bins]

val = {}                                                   # (method, metric) -> (n_obj,) array
for f in FILES:
    for line in open(RESULTS / f):
        r = json.loads(line)
        for k in ("iou", "absrel"):
            if r.get(k) is not None:
                val.setdefault((r["method"], k), np.full(len(objs), np.nan))[r["obj"]] = r[k]
for k, v in val.items():
    assert not np.isnan(v).any(), k

rng = np.random.default_rng(0)
boot_idx = [[rng.integers(0, len(b), len(b)) for _ in range(B)] for b in bins]   # the same resamples for every method


def stats(m, k):
    """Bin means (3,), geomean, and their 95 % bootstrap intervals."""
    v = val[(m, k)]
    means = np.array([v[b].mean() for b in bins])
    bm = np.array([[v[b][boot_idx[i][j]].mean() for i, b in enumerate(bins)] for j in range(B)])   # (B, 3)
    gm_b = np.exp(np.log(bm).mean(1))
    lo, hi = np.percentile(bm, [2.5, 97.5], axis=0), np.percentile(gm_b, [2.5, 97.5])
    return means, float(np.exp(np.log(means).mean())), lo, hi


ST = {(m, k): stats(m, k) for k, ms in (("iou", SEG + ["dino512"]), ("absrel", DEP + ["dino512"])) for m in ms}
out = {f"{m}|{k}": {"bins": dict(zip([b[0] for b in BINS], map(float, s[0]))), "geomean": s[1],
                    "geomean_ci95": list(map(float, s[3]))} for (m, k), s in ST.items()}
json.dump(out, open(ROOT / "results" / "by_size_geomean.json", "w"), indent=1)

# ---- figure 1: one bar per method, the geometric mean over the size bins
def geomean_figure(seg, name):
    """seg: the methods of the segmentation panel; the depth panel always shows DEP."""
    fig, axes = plt.subplots(1, 2, figsize=(ps.TWO_COL, 2.35), gridspec_kw={"width_ratios": [len(seg) + 0.6 * (len(seg) < 6), len(DEP) + 0.6]})
    for ax, (k, ms, title, ylab, better) in zip(axes, [("iou", seg, "NYUv2, single-object segmentation", "Mask IoU (geomean)", "higher"),
                                                       ("absrel", DEP, "NYUv2, single-object depth", "AbsRel (geomean)", "lower")]):
        x = np.arange(len(ms))
        g = np.array([ST[(m, k)][1] for m in ms])
        ci = np.array([ST[(m, k)][3] for m in ms])
        ax.bar(x, g, width=0.68, color=[S.COLOUR[m] for m in ms], edgecolor="none", zorder=2)
        ax.errorbar(x, g, yerr=[g - ci[:, 0], ci[:, 1] - g], fmt="none", ecolor="0.25", elinewidth=0.7, capsize=1.5, zorder=3)
        for xi, gi, hi, m in zip(x, g, ci[:, 1], ms):          # the value written clear of the DINOv3 line
            if k == "iou":                                     # line above the bars: the value inside the bar
                r, gg, b = S.COLOUR[m][:3]
                dark = 0.299 * r + 0.587 * gg + 0.114 * b < 0.6
                ax.text(xi, gi * 0.5, f"{gi:.3f}", ha="center", va="center", fontsize=6.5, rotation=90,
                        color="white" if dark else "0.15")
            else:                                              # line inside the bars: the value above the bar
                ax.text(xi, hi + 0.006, f"{gi:.3f}", ha="center", va="bottom", fontsize=6.5, color="0.15")
        ps.reference(ax, ST[("dino512", k)][1], zorder=1)
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT[m] for m in ms], fontsize=6.5)
        ax.set_xlim(-0.6, len(ms) - 0.4)
        top = max(ci[:, 1].max(), ST[("dino512", k)][1])
        ax.set_ylim(0, top * (1.32 if k == "iou" else 1.45))
        ps.finish(ax, title, None, ylab)
        ax.tick_params(axis="x", length=0)
        if k == "iou":
            ps.better(ax, "higher", loc="right", span=(0.70, 0.95))
        else:
            ps.better(ax, "lower", loc="right", span=(0.97, 0.72))
    fig.legend([ps.handle("dinov3_line")], ["DINOv3-B, whole scene (215 GFLOPs)"], loc="lower center", ncol=1, frameon=False,
               fontsize=7, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(w_pad=1.2, rect=(0, 0.04, 1, 1))
    ps.save(fig, OUT / name)


geomean_figure(SEG, "by_size_geomean")
# the same without CanViT-B in the segmentation panel; the depth panel is unchanged
geomean_figure([m for m in SEG if not m.startswith("canvit")], "by_size_geomean_seg_no_canvit")

# ---- figure 2: grouped bars, small / medium / large / geometric mean
fig, axes = plt.subplots(1, 2, figsize=(ps.TWO_COL, 2.5), gridspec_kw={"width_ratios": [1.35, 1]})
groups = [b[0] for b in BINS] + ["Geomean"]
for ax, (k, ms, title, ylab, better) in zip(axes, [("iou", SEG, "NYUv2, single-object segmentation", "Mask IoU", "higher"),
                                                   ("absrel", DEP, "NYUv2, single-object depth", "AbsRel", "lower")]):
    n = len(ms)
    w = 0.84 / n
    for j, m in enumerate(ms):
        means, gm, lo, hi = ST[(m, k)]
        h = np.r_[means, gm]
        l = np.r_[lo[0], hi[0]]
        u = np.r_[lo[1], hi[1]]
        xs = np.arange(4) + (j - (n - 1) / 2) * w + np.r_[0, 0, 0, 0.25]
        ax.bar(xs, h, width=w * 0.92, color=S.COLOUR[m], edgecolor="none", zorder=2, label=S.NAME[m])
        ax.errorbar(xs, h, yerr=[h - l, u - h], fmt="none", ecolor="0.25", elinewidth=0.5, capsize=0.8, zorder=3)
    d_means, d_gm, _, _ = ST[("dino512", k)]
    for gi, dv in enumerate(np.r_[d_means, d_gm]):                        # DINOv3 as a dashed segment over each group
        c = gi + (0.25 if gi == 3 else 0)
        ax.plot([c - 0.46, c + 0.46], [dv, dv], color="0.3", ls="--", lw=0.9, zorder=4)
    ax.axvline(2.62, color="0.75", lw=0.6, zorder=1)
    ax.set_xticks(np.arange(4) + np.r_[0, 0, 0, 0.25])
    ax.set_xticklabels(groups, fontsize=7)
    tops = [ST[(m, k)][3][1] for m in ms] + [ST[(m, k)][2][1].max() for m in ms]
    ax.set_ylim(0, max(tops) * (1.3 if k == "iou" else 1.4))
    ps.finish(ax, title, None, ylab)
    ax.tick_params(axis="x", length=0)
    if k == "iou":
        ps.better(ax, "higher", loc="right", span=(0.74, 0.97))
    else:
        ps.better(ax, "lower", loc="right", span=(0.98, 0.76))
handles = [plt.Rectangle((0, 0), 1, 1, color=S.COLOUR[m]) for m in SEG] + [ps.handle("dinov3_line")]
labels = [S.NAME[m].replace(", point at the COM", "").replace(" at the COM, 512 px scene", ", 512 px scene") for m in SEG] + \
         ["DINOv3-B, whole scene (215 GFLOPs)"]
fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.17),
           handlelength=1.2, columnspacing=1.2)
fig.tight_layout(w_pad=1.0, rect=(0, 0.05, 1, 1))
ps.save(fig, OUT / "by_size_bars")
print("wrote by_size_geomean and by_size_bars;", {f"{m}|{k}": round(s[1], 4) for (m, k), s in ST.items()})
