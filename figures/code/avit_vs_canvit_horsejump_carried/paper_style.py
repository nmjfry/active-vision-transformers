"""The earlier figure style that the horsejump figure was drawn with. It is not the paper's style sheet
(../common/paperstyle.py), which came later; it is kept here so that the figure is redrawn as it is in the paper.
compose.py uses the theme set on import and W2.

It sets seaborn's paper context, a Times-like font to match the body text, the Paired palette, thin lines, 7 pt labels and
8 pt titles, legends without a frame, two-column width 6.9 in, and a PDF plus a 300 dpi PNG; the y-axis line kept, no
background grid, and "higher/lower is better" shown as an arrow on the plot (better_arrow) rather than in the axis label.
The font is TeX Gyre Termes where TeX Live has installed it, else URW Nimbus Roman (the typeface Termes is derived from),
which Ubuntu ships with ghostscript."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import font_manager

_found = {}
for path in font_manager.findSystemFonts(fontext="otf") + font_manager.findSystemFonts():
    low = path.lower()
    for key in ("texgyretermes", "nimbusroman"):
        if key in low:
            font_manager.fontManager.addfont(path)
            _found[key] = True
FONT = "TeX Gyre Termes" if _found.get("texgyretermes") else ("Nimbus Roman" if _found.get("nimbusroman") else "DejaVu Serif")
sns.set_theme(context="paper", style="ticks", font=FONT,
              rc={"mathtext.fontset": "stix", "axes.edgecolor": "0.4", "axes.grid": False, "pdf.fonttype": 42,
                  "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                  "axes.linewidth": 0.7})
PAIRED = sns.color_palette("Paired")       # 0 light blue, 1 blue, 2 light green, 3 green, 4 pink, 5 red, 6 light orange,
#                                            7 orange, 8 light purple, 9 purple, 10 yellow, 11 brown
W2, W1 = 6.9, 3.3                          # two-column and one-column widths in inches
LW, MS = 1.1, 3.0


def style(ax, title=None, xlabel=None, ylabel=None, despine_left=False):
    if title:
        ax.set_title(title, fontsize=8, pad=3)
    if xlabel is not None:
        ax.set_xlabel(xlabel, fontsize=7, labelpad=1)
    if ylabel is not None:
        ax.set_ylabel(ylabel, fontsize=7, labelpad=1)
    ax.tick_params(axis="both", labelsize=7, pad=1)
    sns.despine(ax=ax, left=despine_left)


def log2_axis(ax, ticks):
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.minorticks_off()


def better_arrow(ax, direction, x=0.97, y=0.95, length=0.16, side="left", text=None, fontsize=6.5):
    """An arrow on the plot pointing the better way, with "lower is better" or "higher is better" beside it, in axes
    coordinates: the arrow runs from (x, y) down by length (direction "lower") or up to (x, y) from y - length ("higher");
    the text sits to the left (side="left") or right of the arrow, at its middle."""
    top, bottom = (y, y - length)
    start, end = ((x, top), (x, bottom)) if direction == "lower" else ((x, bottom), (x, top))
    ax.annotate("", xy=end, xytext=start, xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color="0.25", lw=0.8, mutation_scale=6, shrinkA=0, shrinkB=0))
    dx = -0.012 if side == "left" else 0.012
    ax.text(x + dx, (top + bottom) / 2, text or f"{direction} is better", transform=ax.transAxes, fontsize=fontsize,
            color="0.25", ha="right" if side == "left" else "left", va="center")


def legend(ax, handles=None, labels=None, **kw):
    kw = {"frameon": False, "fontsize": 7, "handlelength": 2.0, "labelspacing": 0.5, **kw}
    return ax.legend(handles, labels, **kw) if handles is not None else ax.legend(**kw)


def save(fig, path_without_suffix):
    fig.savefig(f"{path_without_suffix}.pdf", bbox_inches="tight", pad_inches=0.01)
    fig.savefig(f"{path_without_suffix}.png", dpi=300, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    print("wrote", path_without_suffix)
