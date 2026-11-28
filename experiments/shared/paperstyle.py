"""The paper's figure style. Use it for every paper graph:

    import sys; sys.path.insert(0, "experiments/shared")        # the folder of this file
    import paperstyle as ps
    fig, axes = plt.subplots(1, 2, figsize=(ps.TWO_COL, 2.0))
    ax.plot(x, y, **ps.line("ours")); ps.reference(ax, y_dino); ps.finish(ax, "DAVIS", "GFLOPs", ps.JF + " (higher is better)")
    ps.save(fig, path_without_suffix)

What it sets:
- **Font:** a Times-like serif to match the CVPR body text. TeX Gyre Termes is used if installed (it ships with TeX
  Live). Otherwise Nimbus Roman, from which Termes is derived (its glyphs are practically the same). Mathtext uses STIX.
- **Theme:** seaborn "paper" context and "ticks" style. There is **no background grid**. The **y axis is drawn** with the
  x axis (left and bottom spines, 0.3 grey, with ticks); the top and right spines are removed.
- **Which way is better:** say it with **an arrow on the graph, labelled "higher is better" or "lower is better"**
  (`better(ax, "higher")`), not in the axis label.
- **Sizes:** titles 8 pt, axis labels and ticks 7 pt, lines 1.1 pt, markers 3.5 pt.
- **Colours:** the Paired palette, one fixed colour and marker per method (METHODS below). Ours is Paired 1 (dark blue,
  circles). CanViT-B variants are red, green and orange. DINOv3 is a dashed 0.3-grey line, or a
  grey star where a line does not fit.
- **Width:** two-column 6.9 in (CVPR), one column 3.3 in.
- **Legend:** frameless, 7 pt, in an empty panel or below the axes.
- **Output:** PDF and PNG (300 dpi), tight bounding box with 0.01 in padding.
- **Wording:** "glimpses".
"""
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import font_manager

TWO_COL, ONE_COL = 6.9, 3.3
JF = r"$\mathcal{J}$&$\mathcal{F}$"


def _font():
    files = font_manager.findSystemFonts()
    termes = [f for f in files if "texgyretermes" in f.lower()]
    if termes:
        for f in termes:
            font_manager.fontManager.addfont(f)
        return "TeX Gyre Termes"
    nimbus = [f for f in files if "nimbusroman" in Path(f).name.lower().replace("-", "") and f.endswith(".otf")]
    for f in nimbus:
        font_manager.fontManager.addfont(f)
    return "Nimbus Roman" if nimbus else "serif"


FONT = _font()
sns.set_theme(context="paper", style="ticks", font=FONT,
              rc={"mathtext.fontset": "stix", "axes.grid": False, "axes.edgecolor": "0.3", "axes.linewidth": 0.8,
                  "xtick.color": "0.3", "ytick.color": "0.3", "xtick.major.width": 0.8, "ytick.major.width": 0.8,
                  "xtick.major.size": 2.5, "ytick.major.size": 2.5})
PAIRED = sns.color_palette("Paired")

# one colour and marker per method, the same in every figure (Paired palette indices as in the reference script)
METHODS = {
    "ours": dict(color=PAIRED[1], marker="o"),                 # dark blue
    "ours_alt": dict(color=PAIRED[0], marker="o"),             # light blue: a second variant of ours (e.g. 3 passes)
    "canvit": dict(color=PAIRED[5], marker="s"),               # red
    "canvit_alt": dict(color=PAIRED[3], marker="^"),           # green
    "canvit_alt2": dict(color=PAIRED[7], marker="D"),          # orange
    "canvit_alt3": dict(color=PAIRED[4], marker="s"),          # light red
    "stt": dict(color=PAIRED[9], marker="v"),                  # purple
    "sam": dict(color=PAIRED[8], marker="P"),                  # light purple
    "sam_alt": dict(color=PAIRED[11], marker="X"),             # brown
    "learned": dict(color=PAIRED[2], marker="^"),              # light green: learned positions
    "dinov3": dict(color="0.3", marker="*"),
}


def line(method, **kw):
    """Keyword arguments for ax.plot in the reference style (lw 1.1, markers 3.5)."""
    d = dict(METHODS[method], lw=1.1, markersize=3.5)
    d.update(kw)
    return d


def point(method, **kw):
    """Keyword arguments for a single marker (ax.plot with ls="none"), e.g. one method in a cost plot."""
    d = dict(METHODS[method], ls="none", markersize=4.5, markeredgewidth=0.4, markeredgecolor="white")
    d.update(kw)
    return d


def reference(ax, y, **kw):
    """DINOv3 as a dashed horizontal line, as in the reference."""
    d = dict(color="0.3", ls="--", lw=0.9)
    d.update(kw)
    return ax.axhline(y, **d)


def finish(ax, title=None, xlabel=None, ylabel=None):
    """Title 8 pt, labels and ticks 7 pt; the x and y axes kept, the top and right spines removed, no grid. Write the y
    label without "(higher is better)": use better() for that."""
    if title:
        ax.set_title(title, fontsize=8, pad=3)
    if xlabel is not None:
        ax.set_xlabel(xlabel, fontsize=7, labelpad=1)
    if ylabel is not None:
        ax.set_ylabel(ylabel, fontsize=7, labelpad=1)
    ax.tick_params(axis="both", labelsize=7, pad=1)
    ax.grid(False)
    sns.despine(ax=ax)


def better(ax, direction="higher", loc="left", span=(0.66, 0.95), text=None):
    """An arrow on the graph saying which way is better (in place of "(higher is better)" in the axis label).
    direction "higher" points up, "lower" points down. loc "left" or "right": the inside edge it sits by. span: the
    arrow's extent in axes fraction, from tail to head along y (for "lower", given top to bottom, e.g. (0.34, 0.05)).
    Move it with loc and span where it would cover data."""
    up = direction == "higher"
    y0, y1 = span if up else (span if span[0] > span[1] else (1 - span[0], 1 - span[1]))
    x = 0.04 if loc == "left" else 0.96
    ax.annotate("", xy=(x, y1), xytext=(x, y0), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color="0.3", lw=0.8, mutation_scale=7, shrinkA=0, shrinkB=0))
    ax.text(x + (0.025 if loc == "left" else -0.025), (y0 + y1) / 2, text or f"{direction} is better",
            transform=ax.transAxes, fontsize=6.5, color="0.3", va="center", ha="left" if loc == "left" else "right")


def legend(where, handles, labels, **kw):
    """A frameless 7 pt legend; `where` is an axis (an empty panel, turned off) or a figure."""
    d = dict(frameon=False, fontsize=7, handlelength=2.0, labelspacing=0.6)
    d.update(kw)
    if hasattr(where, "axis") and not hasattr(where, "savefig"):
        where.axis("off")
        d.setdefault("loc", "center")
    return where.legend(handles, labels, **d)


def handle(method, **kw):
    """A legend handle in the reference style."""
    if method == "dinov3_line":
        return plt.Line2D([], [], color="0.3", ls="--", lw=0.9)
    return plt.Line2D([], [], **line(method, **kw))


def save(fig, out):
    """PDF and PNG (300 dpi) next to each other; out is a path without suffix."""
    out = Path(out)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.01)
    fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.01)
