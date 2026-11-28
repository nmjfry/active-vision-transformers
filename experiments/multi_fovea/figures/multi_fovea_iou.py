"""Mask IoU against the number of fixations, STT-B and ours, one line per token set (multi-fovea experiment).

One panel per model, a shared IoU axis. x: the number of fixations of an object (1, 2, 4): the first at the centre of mass
of its ground-truth mask, the others at pixels of the mask (fixed seed, the same for every method). y: mean mask IoU over the
5,507 NYUv2 test objects of com_glance, with its standard error (bars, mostly smaller than the markers).

Lines (the colour is the kind of input, the same in every panel; the dash and the open marker are the variant):
  blue      one fovea a pass, the model's ordinary use: STT-B run once per fovea and the masks combined (solid: the mask with
            the highest predicted IoU; dashed: the union); ours: sequential glimpses on one canvas
  red       overlapping foveas in one pass: every fixation's full pattern (solid, "separate"); the same without the boxes
            that smaller boxes of other fixations cover (dashed, "dropped")
  green     one multi-fovea tiling of the frame in one pass: tile64 (solid) and tile128 (dashed). STT-B has no position
            embedding for a tiling's boxes; the figure uses the more favourable to STT-B of the two rules tried (the higher
            mean IoU over the six tiling points of the scene side drawn; printed when the script runs). At 512 px that is
            the nearest pattern slot of any side relative to the nearest fixation; the nearest slot of the box's own side
            is 0.02 to 0.03 lower (--stt-tile-rule side or nearest draws one rule by name)
The single fovea (n = 1) is an orange diamond in both panels, with a dotted line at its level: the lines of the overlapping sets start there, since one fixation's overlapping set
is its pattern; a tiling of one fixation is a different token set and has its own point at n = 1.

Colours: Paired blue, red, green and orange, set in mf_figstyle.py; every series also differs
by marker and dash, and all numbers are in results/summary_s<S>.csv. The style is the shared paperstyle module (not edited).

    python -B multi_fovea_iou.py                 -> multi_fovea_iou.{pdf,png} (512 px)
    python -B multi_fovea_iou.py --scene 720     -> multi_fovea_iou_720.{pdf,png}
beside this script, or in --out-dir. Needs matplotlib, seaborn and pandas.
"""
import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared"))     # experiments/shared/paperstyle.py
import paperstyle as ps  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from mf_figstyle import ONE_PASS, OVERLAP, TILING, SINGLE, place_better  # noqa: E402

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--scene", type=int, default=512)
ap.add_argument("--free-y", action="store_true", help="each panel its own IoU axis (a variant: _freey)")
ap.add_argument("--stt-tile-rule", default="best", choices=("best", "nearest", "side"))
ap.add_argument("--out-dir", type=Path, default=HERE, help="folder for the .pdf and .png (default: beside this script)")
a = ap.parse_args()
S = a.scene
d = pd.read_csv(HERE.parent / f"results/summary_s{S}.csv").set_index(["method", "n"])
tile_mean = {r: sum(d.loc[(f"stt_joint_{c}{r}", n), "iou"] for c in ("tile64", "tile128") for n in (1, 2, 4)) / 6
             for r in ("", "_nearest")}
if a.stt_tile_rule == "best":                                 # the position rule under which STT-B's tilings score higher
    STT_TILE_RULE = max(tile_mean, key=tile_mean.get)
else:
    STT_TILE_RULE = "_nearest" if a.stt_tile_rule == "nearest" else ""
print(f"STT-B tilings, mean IoU over tile64 and tile128 at n = 1, 2, 4: same-side rule {tile_mean['']:.4f}, any-side rule "
      f"{tile_mean['_nearest']:.4f}; drawn: {'any side' if STT_TILE_RULE else 'same side'}")
X = {1: 0, 2: 1, 4: 2}

PANELS = {512: [("stt", "STT-B (released), 512 px scene"), ("ours512", "Ours (512 px model, 1 pass)")],
          720: [("stt", "STT-B, 720 px scene"), ("src720", "Ours 720 px, source run"),
                ("tile720", "Ours, token-set fine-tune"), ("tilelv720", "Ours, level-set fine-tune")]}[S]


def series(model):
    """(label key, colour, dashed, marker, [(method, n), ...]) for a panel."""
    tile_rule = STT_TILE_RULE if model == "stt" else ""
    if model == "stt":
        one = "stt_ref"
        out = [("pass_best", ONE_PASS, False, "o", [(one, 1), ("stt_indep_best", 2), ("stt_indep_best", 4)]),
               ("pass_union", ONE_PASS, True, "o", [(one, 1), ("stt_indep_union", 2), ("stt_indep_union", 4)])]
        j = "stt_joint_"
    else:
        one = f"{model}_single"
        out = [("pass_best", ONE_PASS, False, "o", [(one, 1), (f"{model}_seq", 2), (f"{model}_seq", 4)])]
        j = f"{model}_joint_"
    out += [("separate", OVERLAP, False, "s", [(one, 1), (j + "separate", 2), (j + "separate", 4)]),
            ("dropped", OVERLAP, True, "s", [(one, 1), (j + "dropped", 2), (j + "dropped", 4)]),
            ("tile64", TILING, False, "^", [(j + "tile64" + tile_rule, n) for n in (1, 2, 4)]),
            ("tile128", TILING, True, "^", [(j + "tile128" + tile_rule, n) for n in (1, 2, 4)])]
    return one, out


ONE = dict(color=SINGLE, marker="D", ls="none", markersize=5.2, markeredgecolor="white", markeredgewidth=0.5)  # single fovea


def style(colour, dashed, marker):
    return dict(color=colour, marker=marker, lw=1.2, markersize=3.8, ls=(0, (3, 1.6)) if dashed else "-",
                markerfacecolor="white" if dashed else colour, markeredgecolor=colour, markeredgewidth=0.9)


n_p = len(PANELS)
fig, axes = plt.subplots(1, n_p, figsize=(ps.TWO_COL, 2.55 if n_p == 2 else 2.35), sharey=not a.free_y)
lims = []
lo, hi = 1.0, 0.0
for ax, (model, title) in zip(axes, PANELS):
    one, ser = series(model)
    y1 = d.loc[(one, 1), "iou"]
    ax.axhline(y1, color=SINGLE, ls=(0, (1, 2)), lw=0.9, zorder=1)
    for name, colour, dashed, marker, pts in ser:
        xs = [X[n] for _, n in pts]
        ys = [d.loc[p, "iou"] for p in pts]
        es = [d.loc[p, "iou_se"] for p in pts]
        ax.errorbar(xs, ys, yerr=es, fmt="none", ecolor=colour, elinewidth=0.7, zorder=2)
        own = pts[0] == (one, 1)                                # the line starts at the single fovea: no marker of its own there
        ax.plot(xs, ys, zorder=3 if dashed else 4, markevery=[1, 2] if own else None, **style(colour, dashed, marker))
        lo, hi = min(lo, min(ys)), max(hi, max(ys))
        lims.append((ax, min(ys), max(ys)))
    ax.plot([0], [y1], zorder=6, clip_on=False, **ONE)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["1", "2", "4"])
    ax.set_xlim(-0.25, 2.25)
    ps.finish(ax, title, "fixations per object", "mask IoU" if ax is axes[0] else None)
if a.free_y:
    for ax in axes:
        l, h = min(v[1] for v in lims if v[0] is ax), max(v[2] for v in lims if v[0] is ax)
        ax.set_ylim(l - 0.1 * (h - l), h + 0.08 * (h - l))
        ax.set_ylabel("mask IoU", fontsize=7, labelpad=1)
else:
    pad = 0.06 * (hi - lo)
    axes[0].set_ylim(lo - pad, hi + pad)

H = lambda colour, dashed, marker: plt.Line2D([], [], **style(colour, dashed, marker))
handles = [plt.Line2D([], [], **ONE), plt.Line2D([], [], ls="none"),
           H(ONE_PASS, False, "o"), H(ONE_PASS, True, "o"), H(OVERLAP, False, "s"), H(OVERLAP, True, "s"), H(TILING, False, "^"),
           H(TILING, True, "^")]
labels = ["single fovea", "",
          "one fovea a pass (STT-B: best mask by predicted IoU; ours: sequential)", "one fovea a pass, STT-B: union of the masks",
          "overlapping foveas in one pass", "overlapping foveas, covered boxes dropped",
          "multi-fovea tiling in one pass (tile64)", "multi-fovea tiling (tile128)"]
order = [0, 2, 4, 6, 1, 3, 5, 7]                                # the legend fills by column: put the pairs side by side
fig.tight_layout(rect=(0, 0.245 if n_p == 2 else 0.265, 1, 1), w_pad=1.2)
ps.legend(fig, [handles[i] for i in order], [labels[i] for i in order], loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.012),
          columnspacing=2.0, handlelength=2.6, labelspacing=0.4)
for ax in axes:
    place_better(ax, "higher", prefer=("left", "right"))
out = a.out_dir / (("multi_fovea_iou" if S == 512 else f"multi_fovea_iou_{S}") + ("_freey" if a.free_y else "") +
              ({"best": "", "side": "_sttside", "nearest": "_sttany"}[a.stt_tile_rule]))
ps.save(fig, out)
print("wrote", out.with_suffix(".pdf"))
