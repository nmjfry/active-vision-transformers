"""What the ImageNet figure needs to be drawn as the paper's graphs are.

The style is the paper's own (../common/paperstyle.py). The figure follows the paper's line graph of ours against CanViT-B
(glimpse strategy, pixel budget, memory and latency; ../compute_pixels_memory_latency_theme/plot_theme.py): a pale background
grid, every marker edged in its line's colour, a hollow marker for the policy a model was trained with, CanViT-B's lines
dashed, and the legend in tinted blocks, one a model family.

    Our family is blue and purple, CanViT-B's orange (the style's palette); a policy that is in that graph has its colour and
    marker there (our U-IID periwinkle hollow circle, our Obj mauve triangle, CanViT-B's best coral diamond).
    Glimpse counts are on a log-2 axis, with a marker at 1, 2, 4, 8, 16 and 21 glimpses.
"""
import csv
import sys
from pathlib import Path

STYLE_DIR = Path(__file__).resolve().parents[1] / "common"
sys.path.insert(0, str(STYLE_DIR))
import paperstyle as ps  # noqa: E402

ps.use()
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.transforms import offset_copy  # noqa: E402

HERE = Path(__file__).resolve().parent
AVIT, CANVIT, CANVIT_REL_SAV, CANVIT_DV3_SAV = ("aViT-20k", "CanViT-B, released", "CanViT-B, released weights, SA-V",
                                                 "CanViT-B, DINOv3 backbone, SA-V")            # the style's model slots
OBJ = "OBJ-0.25@n512"                       # glimpses around YOLO11-nano boxes (the paper's Obj policy)
COUNTS = (1, 2, 4, 8, 16, 21)               # the glimpse counts that get a marker and a tick
DASHED = (0, (3.2, 1.6))                    # that graph's dash
MARK = dict(markersize=3, mew=0.8)          # that graph's markers
# that graph's colours of the policies (plot_theme.py's _F and _C): shades of the two families
AVIT_UIID, AVIT_OBJ, CANVIT_IID = "#7f93cc", "#c48bb8", "#f4a261"
_CANVIT_SHADES = ps.shades(CANVIT, 4, hue=ps.SHADE_HUE, L=(0.32, 0.80))     # further shades of CanViT-B's hue, dark to light
CANVIT_OBJ = _CANVIT_SHADES[2]                                              # amber
CANVIT_RANDOM_OWN, CANVIT_RANDOM_OURS = _CANVIT_SHADES[0], _CANVIT_SHADES[3]   # the two 20k runs from a random start
TINT = {"aViT": (*to_rgb(ps.colour(AVIT, variant=True)), 0.22), "CanViT-B": (*to_rgb(ps.colour(CANVIT, variant=True)), 0.25)}


def curves():
    """curve(key, policy) -> [(glimpses, top-1 %)] from imagenet_cls20k.csv."""
    rows = list(csv.DictReader(open(HERE / "imagenet_cls20k.csv")))
    return lambda k, p: sorted((int(r["glimpses"]), float(r["top1"])) for r in rows if r["key"] == k and r["policy"] == p)


def plot(ax, pts, colour, marker, hollow=False, dashed=False, zorder=3):
    """One curve as the paper's line graph draws them: the line through every glimpse count, a marker at COUNTS, edged in the line's colour."""
    line, = ax.plot([g for g, _ in pts], [v for _, v in pts], color=colour, marker=marker, mec=colour,
                    mfc=ps.SHEET if hollow else colour, ls=DASHED if dashed else "-", zorder=zorder,
                    markevery=[i for i, (g, _) in enumerate(pts) if g in COUNTS], **MARK)
    return line


def frame(ax, ylim, xlabel=True, labels=True):
    """The axes of the paper's line graph: glimpses on a log-2 axis, a pale grid under the data."""
    ps.glimpse_axis(ax, counts=COUNTS, label="Glimpses" if xlabel else None)
    ax.set_xlim(0.9, 23.5)
    ax.set_ylim(*ylim)
    ax.grid(True, color=ps.GRID, lw=0.8)
    ax.set_axisbelow(True)
    if not labels:
        ax.tick_params(labelbottom=False)


def title(ax, letter, text):
    """The panel heading of the paper's line graph: the title centred over the axes and a bold tag at the left."""
    fig = ax.figure
    up = 4
    ax.text(0.5, 1, text, ha="center", va="baseline", fontsize=ps.TYPE["title"],
            transform=offset_copy(ax.transAxes, fig=fig, y=up, units="points"))
    return ax.text(0, 1, f"({letter})", ha="left", va="baseline", fontsize=ps.TYPE["title"], fontweight="bold",
                   transform=offset_copy(ax.transAxes, fig=fig, x=-0.3 * 72, y=up, units="points"))


# How long each model was trained: (optimiser steps, scenes a step, data); the legends give the steps. The released CanViT-B: canvit_pytorch/pretrain/config.py (batch 64, 2,000,000 steps; its
# README: 13.2 million ImageNet-21k scenes, 1 billion glimpses, from a random initialisation). The others: the runs' arguments.
TRAINING = {
    "ours_cls": (20_000, 8, "SA-V"),                 # its encoder starts from DINOv3's weights
    "cvt_released": (2_000_000, 64, "ImageNet-21k"),
    "cvt_rel_ours": (20_000, 8, "SA-V"),             # on top of the released weights
    "cvt_dv3_ours": (20_000, 8, "SA-V"),
    "cvt_rand_theirs": (20_000, 64, "SA-V"),
    "cvt_rand_ours": (20_000, 8, "SA-V"),
}


def iterations(key):
    """A model's training iterations as the legends write them: 20k, 150k, 2M."""
    steps = TRAINING[key][0]
    return f"{steps / 1e6:g}M" if steps >= 1_000_000 else f"{steps / 1e3:g}k"


LEGEND_PT = ps.TYPE["legend"]
HEADER_H, ROW_GAP, BLOCK_PAD = LEGEND_PT * 1.3 / 72, 0.45, 0.03      # inches a header line, font sizes, inches


def legend_height(rows, header_lines=1):
    """The height in inches of legend_blocks' legend with this many rows, its header of header_lines lines included."""
    return header_lines * HEADER_H + 0.04 + rows * LEGEND_PT * (1 + ROW_GAP) / 72 + 2 * BLOCK_PAD


def legend_blocks(fig, groups, top, left, right, header_lines=1, gaps=None, below=None):
    """The legend of the paper's line graph: one block a group, side by side, each with its name above and a tinted rounded background; the
    room left over goes between the blocks. groups: [(name or None, tint family or None, [(handle, label)])], a name of
    up to header_lines lines; a block is as wide as the wider of its entries and its name. top: the top of the legend
    (inches from the figure's bottom); left, right: its span (inches). gaps: the room after each block but the last
    (inches); the legend is then centred in its span instead of filling it. below: (handle, label, n), an entry without a
    block, centred under the first n blocks, on the row after the longest of them."""
    W, H = fig.get_size_inches()
    entries_top = (top - header_lines * HEADER_H - 0.04 - BLOCK_PAD) / H
    common = dict(loc="upper left", frameon=False, fontsize=LEGEND_PT, markerscale=1.4, handlelength=2.0, handletextpad=0.8,
                  columnspacing=1.2, labelspacing=ROW_GAP, borderpad=0, borderaxespad=0, ncol=1)
    legends = [fig.legend([h for h, _ in members], [t for _, t in members], bbox_to_anchor=(0, entries_top), **common)
               for _, _, members in groups]
    heads = [fig.text(0, 0, name or "", ha="center", va="bottom", fontsize=LEGEND_PT, linespacing=1.3) for name, _, _ in groups]
    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    pad_x, pad_top, pad_bottom = 0.06 / W, BLOCK_PAD / H, 0.012 / H
    inner = [inv.transform_bbox(legend.get_window_extent()).width for legend in legends]
    widths = [max(w, inv.transform_bbox(head.get_window_extent()).width if name else 0)
              for w, head, (name, _, _) in zip(inner, heads, groups)]
    room = right / W - left / W - sum(widths) - 2 * pad_x * len(widths)
    if gaps is None:
        gaps = [room / max(1, len(widths) - 1)] * (len(widths) - 1)
        x = left / W + pad_x
    else:
        assert len(gaps) == len(widths) - 1, "one gap between each two blocks"
        gaps = [g / W for g in gaps]
        room -= sum(gaps)
        x = left / W + room / 2 + pad_x
    assert room >= 0 and min(gaps, default=1) > 0.03 / W, f"the legend does not fit its span: {room * W:.2f} in left over"
    starts = []
    for legend, width, gap in zip(legends, widths, [*gaps, 0]):
        legend.set_bbox_to_anchor((x, entries_top), transform=fig.transFigure)
        starts.append(x)
        x += width + 2 * pad_x + gap
    if below is not None:
        handle, label, n = below
        middle = (starts[0] - pad_x + starts[n - 1] + widths[n - 1] + pad_x) / 2
        row = max(len(members) for _, _, members in groups[:n])
        y = entries_top - row * LEGEND_PT * (1 + ROW_GAP) / 72 / H
        under = fig.legend([handle], [label], bbox_to_anchor=(middle, y), **{**common, "loc": "upper center"})
        legends.append(under)
    fig.canvas.draw()
    for (name, family, _), legend, head, x, width in zip(groups, legends, heads, starts, widths):
        if name is None:
            continue
        texts = [inv.transform_bbox(text.get_window_extent()) for text in legend.get_texts()]
        x0, x1 = x - pad_x, x + width + pad_x
        y0, y1 = min(b.y0 for b in texts) - pad_bottom, max(b.y1 for b in texts) + pad_top
        fig.patches.append(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.008",
                                          transform=fig.transFigure, facecolor=TINT[family], edgecolor="none", zorder=-1))
        head.set_position(((x0 + x1) / 2, y1 + 0.04 / H))
    return legends


def reference_handle():
    """The legend's handle of DINOv3-B's dashed line (ps.reference)."""
    import matplotlib.pyplot as plt
    return plt.Line2D([], [], color=ps.REFERENCE, ls=ps.REFERENCE_LS, lw=ps.LW)


def spread(values, gap):
    """Label heights for the values: each at its value where there is room, otherwise moved apart by gap, a crowded group
    keeping its mean."""
    order = sorted(range(len(values)), key=lambda i: -values[i])
    groups = [[i] for i in order]
    place = lambda g: [sum(values[i] for i in g) / len(g) + gap * ((len(g) - 1) / 2 - j) for j in range(len(g))]   # noqa: E731
    merged = True
    while merged:
        merged = False
        for a in range(len(groups) - 1):
            if place(groups[a])[-1] - place(groups[a + 1])[0] < gap:
                groups[a:a + 2] = [groups[a] + groups[a + 1]]
                merged = True
                break
    out = [0.0] * len(values)
    for g in groups:
        for i, y in zip(g, place(g)):
            out[i] = y
    return out
