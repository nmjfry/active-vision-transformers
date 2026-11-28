"""The paper's five-panel figure on glimpse strategy, pixel budget, memory and latency, in the paper's style (../common/
paperstyle.py). Writes compute_pixels_memory_latency_theme.pdf and .png beside itself, or into the folder given:
    python plot_theme.py [OUTPUT_FOLDER]

Colours, in the families of (e)'s bars: aViT's Obj-Tile navy and U-IID periwinkle (the encoder's blue), Obj-Overlap plum and Obj
mauve (the tokenisation's purple); CanViT-B's EG-C2F coral and R-IID light orange (the canvas update's orange). A fine-tuned model
is drawn hollow in its base policy's colour. (d) is in the colours of the policies it shows (aViT U-IID, CanViT-B R-IID). DINOv3-B
is the style's reference grey. The axes are the style's, with a pale background grid and the y axis line; every marker is
edged in its line's colour.

Five panels in a row: (a)-(c) DAVIS 2017 J&F with the canvas reset at each frame, K = 1, 2, 4, 8, 16 glimpses a frame, at 1 canvas
update a glimpse; (d) memory carried against reset on video segmentation; (e) aViT's time by part.

(a) aViT's strategies and (b) aViT and CanViT-B: J&F against GFLOPs per frame.
(c) Pixel budget: J&F against the pixels a frame's glimpses sample, as a share of the scene's pixels: a token of side s px samples
    min(1, (16/s)^2) of the scene pixels it covers, and where glimpses overlap only the finest sampling counts; DINOv3-B on the
    512 px scene is 100 %.
(d) Memory carry vs. reset: aViT U-IID and CanViT-B R-IID, carry solid and reset dashed (the Memory legend, lines only), each
    with its method's hollow marker, K = 1, 2, 4, 8: the output's cosine similarity with DINOv3-B's features of the same frame,
    geometric mean of DAVIS 2017, YouTube-VOS and MOSE, frame 0 left out (the benchmark's runs at 3 canvas updates a glimpse).
(e) aViT's time by part on iPhone 13, Ryzen 9950X and Jetson Nano, one glimpse a frame: foveation and tokenisation, encoder and
    canvas update as shares of aViT's own time.

Data: (a)-(c) two_data_loop1.json; (d) cosine_carry_reset.csv; (e) breakdown_digitised.csv. aViT's strategies are shown as
Obj-Tile (BOX-MFO-T64), Obj-Overlap (BOX-MFO, separate patterns) and Obj (BOX-CYC), "Finetuned" for the model fine-tuned on
glimpses of several fixations; the data keeps the benchmark's names. Text drawn in the figure says "Ours" where the model is set
beside others and "aViT" where it is named on its own.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.transforms import offset_copy

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))     # the style sheet
import paperstyle as ps  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402

ps.use()          # the theme: font, sizes, axes in grey with no grid, no top or right spine
PS_AVIT, PS_CANVIT = "aViT-20k", "released CanViT-B"      # the style's model slots: aViT 0 (navy), the released CanViT-B 3 (coral)

HERE = Path(__file__).resolve().parent
DATA = json.load(open(HERE / "two_data_loop1.json"))
COSINE = list(csv.DictReader(open(HERE / "cosine_carry_reset.csv")))
BREAKDOWN = HERE / "breakdown_digitised.csv"
# the policies in the three colour families of (e)'s bars: aViT's tiling and random policies in its blues (navy, and the
# periwinkle of (e)'s encoder made deep enough for a line), its other object policies in the purple of (e)'s tokenisation
# (plum, mauve), CanViT-B in the orange of (e)'s canvas update (coral, light orange)
_F = {"BOX-MFO-T64": "#32519b", "U-IID": "#7f93cc", "BOX-MFO separate": "#9d5988", "BOX-CYC": "#c48bb8"}
_C = {"EG-C2F": "#e8765b", "R-IID": "#f4a261"}
DASHED = (0, (3.2, 1.6))
# a line's dash is the canvas: dashed reset, solid carry (the Memory legend); a marker is the method (policy and model), whatever the
# canvas. CanViT-B's lines in (b) and (c) are reset runs: dashed
LINE_STYLE = {"CanViT-B, R-IID (trained)": DASHED, "CanViT-B, EG-C2F (best)": DASHED}
paired = None
STYLE = {      # data label -> (line style, drawing order): CanViT-B under aViT, the fine-tuned aViT on top
    "CanViT-B, R-IID (trained)": (dict(color=_C["R-IID"], marker="D", mfc="white"), 3),
    "CanViT-B, EG-C2F (best)": (dict(color=_C["EG-C2F"], marker="D"), 3),
    "aViT, U-IID (trained)": (dict(color=_F["U-IID"], marker="o", mfc="white"), 4),
    "aViT, BOX-CYC": (dict(color=_F["BOX-CYC"], marker="^"), 4.5),
    "aViT, BOX-MFO separate": (dict(color=_F["BOX-MFO separate"], marker="s"), 5),
    "aViT, BOX-MFO separate FT": (dict(color=_F["BOX-MFO separate"], marker="s", mfc="white"), 5.5),
    "aViT, BOX-MFO-T64": (dict(color=_F["BOX-MFO-T64"], marker="o"), 6),
    "aViT, BOX-MFO-T64 FT (best)": (dict(color=_F["BOX-MFO-T64"], marker="o", mfc="white"), 6.5),
}
SHOWN = {      # data label -> legend name
    "aViT, U-IID (trained)": "U-IID (trained)", "aViT, BOX-MFO-T64 FT (best)": "Obj-Tile Finetuned (best)", "aViT, BOX-MFO-T64": "Obj-Tile",
    "aViT, BOX-MFO separate FT": "Obj-Overlap Finetuned", "aViT, BOX-MFO separate": "Obj-Overlap", "aViT, BOX-CYC": "Obj",
    "CanViT-B, R-IID (trained)": "R-IID (trained)", "CanViT-B, EG-C2F (best)": "EG-C2F (best)",
}
AVIT_ALL = ["aViT, U-IID (trained)", "aViT, BOX-CYC", "aViT, BOX-MFO-T64 FT (best)", "aViT, BOX-MFO separate FT", "aViT, BOX-MFO-T64",
             "aViT, BOX-MFO separate"]      # filled column by column, three columns: U-IID over Obj, the two Finetuned, then their bases
CANVIT = ["CanViT-B, R-IID (trained)", "CanViT-B, EG-C2F (best)"]
MEMORY = {"aViT": "aViT, U-IID (trained)", "CanViT-B": "CanViT-B, R-IID (trained)"}      # CSV model -> the line whose colour and marker it takes
MEMORY_DASH = {"carry": "-", "reset": DASHED}      # (d): carry solid, reset dashed; both with the method's own marker
# (title lines, x key, lines drawn)
PANELS = [(["Our strategies"], "gflops", set(AVIT_ALL)),
          (["Ours and CanViT-B"], "gflops", {"aViT, U-IID (trained)", "aViT, BOX-MFO-T64 FT (best)", "aViT, BOX-MFO-T64", *CANVIT}),
          (["Pixel budget"], "info", {"aViT, U-IID (trained)", "aViT, BOX-MFO-T64 FT (best)", "aViT, BOX-MFO separate FT", "aViT, BOX-CYC", *CANVIT}),
          (["Memory carry vs. reset", "(video segmentation)"], "cosine", set())]
AXES_W, AXES_H = 1.40, 2.1 / 1.188                  # (a)-(d), inches
E_SHIFT = 0.15                                      # (e) stands this much further from (d) (its legend is its own) and is this much narrower
WIDTHS = [AXES_W] * 4 + [AXES_W - E_SHIFT]
LEFT, RIGHT, TOP = 0.5, 0.12, 0.42
GAPS = [0.3, 0.3, 0.52, 0.52 + E_SHIFT]            # between neighbouring panels; the last two hold (d)'s and (e)'s y-axis titles
UNDER = 0.31                                        # from the axes' bottom to the bottom of the x-axis title
LEGEND_GAP = -0.01                                  # from there to the top of the legend's header line (its line height has room of its own)
TITLE_PT, LABEL_PT, TICK_PT, ENTRY_PT, HEADER_PT, TAG_PT = 9, 8, 8, 8.5, 8.5, 11.25
TITLE_PAD, TITLE_LINE = 3, TITLE_PT * 1.25          # points: a title's lines sit at fixed heights, the upper line level in every panel
TAG_X = 0.24                                        # inches left of the axes, where (a)-(d) start
HANDLE, TEXT_PAD, ROWS = 2.0, 0.8, 0.45             # legend handle length and text gap (font sizes), row spacing
LEGEND_ROWS = 2
TINT = {"aViT": (*to_rgb(ps.colour(PS_AVIT, variant=True)), 0.22), "CanViT-B": (*to_rgb(ps.colour(PS_CANVIT, variant=True)), 0.25),
        "Memory": (0.5, 0.5, 0.5, 0.13)}
# the style draws marker edges white (rcParams lines.markeredgecolor); the hollow markers (mfc white) need an edge in the
# line's colour, as seaborn's theme gave them, or they vanish into gaps in the line
# so every marker, filled or hollow, is edged in its line's colour: at 3 pt markers a white edge of 0.8 pt leaves little of
# a filled one
for _style, _ in STYLE.values():
    _style["mec"] = _style["color"]
# (d): each model in the colour of the policy it runs there, as the legend shows it: aViT U-IID periwinkle, CanViT-B R-IID
# light orange, for both carry and reset
MEMORY_STYLE = {"aViT": dict(color=_F["U-IID"], marker="o", mfc="white", mec=_F["U-IID"]),
                "CanViT-B": dict(color=_C["R-IID"], marker="D", mfc="white", mec=_C["R-IID"])}
PARTS = ["tokens", "encoder", "update"]          # along a bar, bottom up
STAGES = ["Foveation and tokenisation", "Encoder", "Canvas update"]      # the parts
# the parts' fills: light shades of the palette's (../common/palette.json: the
# family slots: tokens Learned's slot 4, encoder aViT's slot 0, update CanViT-B's slot 3), white seams, numbers in its ink
STAGE_COLOURS = ["#d4b2c8", "#9dafd4", "#fac3b5"]
INK, SHEET = "#262626", "#ffffff"                   # paperstyle.INK, paperstyle.SHEET


def ink_on(fill):
    """INK or white, whichever has more contrast on `fill` (WCAG relative luminance)."""
    def lum(c):
        rgb = [int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        rgb = [v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4 for v in rgb]
        return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
    y, ink = lum(fill), lum(INK)
    return INK if (y + 0.05) / (ink + 0.05) > 1.05 / (y + 0.05) else SHEET


HARDWARE = ["iPhone 13", "Ryzen 9950X", "Jetson Nano"]

header_h, pad = HEADER_PT * 1.3 / 72, 0.03
legend_h = header_h + 0.04 + LEGEND_ROWS * (ENTRY_PT * (1 + ROWS)) / 72 + 2 * pad
bottom = UNDER + LEGEND_GAP + legend_h
W, H = LEFT + sum(WIDTHS) + sum(GAPS) + RIGHT, bottom + AXES_H + TOP
fig = plt.figure(figsize=(W, H))
lefts = [LEFT + sum(WIDTHS[:i]) + sum(GAPS[:i]) for i in range(5)]
axes = [fig.add_axes([x / W, bottom / H, w / W, AXES_H / H]) for x, w in zip(lefts, WIDTHS)]
handles, tags, memory_lines = {}, [], {}
series = {s["label"]: s for s in DATA["series"]}
teacher = DATA["teacher"]

for i, (ax, (title, xk, keep)) in enumerate(zip(axes[:4], PANELS)):
    for label in STYLE:      # drawing order as STYLE, layered by zorder
        if label in keep:
            style, layer = STYLE[label]
            points = series[label]["points"]
            assert [p["K"] for p in points] == [1, 2, 4, 8, 16], label
            handles[label], = ax.plot([p[xk] for p in points], [p["jf"] for p in points], lw=1.0, markersize=3, mew=0.8, ls=LINE_STYLE.get(label, "-"), zorder=layer, **style)
    if xk in ("gflops", "info"):
        handles["DINOv3-B"], = ax.plot([teacher[xk]], [teacher["jf"]], marker="*", color=ps.REFERENCE, markersize=6, mec=ps.REFERENCE, mew=0.8, ls="none", zorder=8)   # the edge in the star's own colour
        low = min(p["jf"] for label in keep for p in series[label]["points"])
        ax.set_ylim(14 if low < 35 else 5 * int((low - 1.5) // 5), 70)
    if xk == "gflops":
        ax.set_xscale("log")
        ax.set_xticks([20, 50, 100, 200, 400])
        ax.set_xticklabels(["20", "50", "100", "200", "400"])
        ax.set_xlim(14, 480)
        ax.set_xlabel("GFLOPs per frame", fontsize=LABEL_PT, labelpad=1)
    elif xk == "info":
        ax.set_xlim(0, 104)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel("pixels sampled (% of the scene)", fontsize=LABEL_PT, labelpad=1)
    else:
        for model, label in MEMORY.items():
            style, layer = MEMORY_STYLE[model], STYLE[label][1]
            rows = sorted((r for r in COSINE if r["model"] == model), key=lambda r: int(r["K"]))
            assert [int(r["K"]) for r in rows] == [1, 2, 4, 8], model
            x = [float(r["gflops"]) for r in rows]
            for state in ("carry", "reset"):
                line, = ax.plot(x, [float(r[state]) for r in rows], lw=1.0, markersize=3, mew=0.8, ls=MEMORY_DASH[state],
                                zorder=layer + (0.1 if state == "carry" else 0), **style)
                memory_lines.setdefault(state, []).append(line)      # aViT's, then CanViT-B's
        ax.set_xscale("log")
        ax.set_xticks([20, 50, 100, 200])
        ax.set_xticklabels(["20", "50", "100", "200"])
        ax.set_xlim(14, 240)
        ax.set_xlabel("GFLOPs per frame", fontsize=LABEL_PT, labelpad=1)
        ax.set_ylabel("Cosine to DINOv3-B (geometric mean)", fontsize=LABEL_PT, labelpad=1)
    if i == 0:
        ax.set_ylabel(r"DAVIS 2017 $\mathcal{J}$&$\mathcal{F}$", fontsize=LABEL_PT, labelpad=1)
    ax.minorticks_off()
    ax.grid(True, color="0.9", lw=0.8)          # pale background lines (as seaborn's whitegrid)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", labelsize=TICK_PT, pad=1)
    sns.despine(ax=ax)                  # the theme keeps the y axis
    upper = TITLE_PAD + TITLE_LINE      # the upper title line's baseline above the axes, points
    for row, line in enumerate(title):
        ax.text(0.5, 1, line, ha="center", va="baseline", fontsize=TITLE_PT,
                transform=offset_copy(ax.transAxes, fig=fig, y=upper - row * TITLE_LINE, units="points"))
    tags.append(ax.text(0, 1, f"({'abcde'[i]})", ha="left", va="baseline", fontsize=TAG_PT, fontweight="bold",
            transform=offset_copy(ax.transAxes, fig=fig, x=-TAG_X * 72, y=upper, units="points")))

# (e) aViT's time by part (1.25 in wide, 0.15 in further from (d))
shares = {d: {} for d in HARDWARE}
for r in csv.DictReader(line for line in open(BREAKDOWN) if not line.startswith("#")):
    if r["model"] == "aViT":
        shares[r["device"]][r["part"]] = float(r["share_pct"])
ax = axes[4]
for x, dev in enumerate(HARDWARE):
    total, y = sum(shares[dev][p] for p in PARTS), 0.0
    for part, colour in zip(PARTS, STAGE_COLOURS):
        h = 100 * shares[dev][part] / total      # the part's share of aViT's own time
        ax.bar(x, h, bottom=y, width=0.62, color=colour, lw=0.4, edgecolor=SHEET, zorder=2)
        if h >= 9:                                # room for the number
            ax.text(x, y + h / 2, f"{h:.0f}", ha="center", va="center", fontsize=TICK_PT, color=ink_on(colour), zorder=3)
        y += h
ax.set_ylim(0, 100)
ax.set_yticks([0, 50, 100])
ax.set_xlim(-0.6, len(HARDWARE) - 0.4)
ax.set_xticks(range(len(HARDWARE)))
ax.set_xticklabels([dev.replace(" ", "\n") for dev in HARDWARE], linespacing=1.0)
ax.grid(True, axis="y", color="0.9", lw=0.8)
ax.set_axisbelow(True)
ax.grid(axis="x", visible=False)
ax.set_ylabel("% of aViT's time", fontsize=LABEL_PT, labelpad=1)
ax.tick_params(axis="x", length=0, labelsize=TICK_PT, pad=2)
ax.tick_params(axis="y", labelsize=TICK_PT, pad=1)
sns.despine(ax=ax)
upper = TITLE_PAD + TITLE_LINE
ax.text(0.5, 1, "aViT's time by part", ha="center", va="baseline", fontsize=TITLE_PT,
        transform=offset_copy(ax.transAxes, fig=fig, y=upper, units="points"))
tags.append(ax.text(0, 1, "(e)", ha="left", va="baseline", fontsize=TAG_PT, fontweight="bold",
                    transform=offset_copy(ax.transAxes, fig=fig, x=-TAG_X * 72, y=upper, units="points")))
# the legend's carry and reset: grey lines
handles["carry"], = plt.plot([], [], color="0.35", lw=1.0, ls=MEMORY_DASH["carry"])      # line only: the marker belongs to the method
handles["reset"], = plt.plot([], [], color="0.35", lw=1.0, ls=MEMORY_DASH["reset"])

# one legend per block, side by side in two rows, spread across the figure: the room left over goes between blocks
entries_top = (bottom - UNDER - LEGEND_GAP - header_h - 0.04 - pad) / H
common = dict(loc="upper left", frameon=False, fontsize=ENTRY_PT, markerscale=1.4, handlelength=HANDLE, handletextpad=TEXT_PAD, columnspacing=1.2,
              labelspacing=ROWS, borderpad=0, borderaxespad=0)
OWN = {}      # per-block legend settings
groups = [("aViT", AVIT_ALL, 3), ("CanViT-B", CANVIT, 1), ("Memory", ["carry", "reset"], 1), (None, ["DINOv3-B"], 1)]
legends = [fig.legend([handles[n] for n in members], [SHOWN.get(n, n) for n in members], ncol=ncol, bbox_to_anchor=(0, entries_top),
                      **{**common, **OWN.get(name, {})})
           for name, members, ncol in groups]
fig.canvas.draw()
inv = fig.transFigure.inverted()
pad_x, pad_top, pad_bottom = 0.06 / W, pad / H, 0.012 / H
widths = [inv.transform_bbox(legend.get_window_extent()).width for legend in legends]
# from the figure's left edge (the left of (a)'s y-axis title and tag) to the right edge of (d)
span_left = min(inv.transform_bbox(t.get_window_extent()).x0 for t in [axes[0].yaxis.label, tags[0]])
span_right = (lefts[3] + AXES_W) / W
gap = (span_right - span_left - sum(widths) - 2 * pad_x * len(widths)) / (len(widths) - 1)
print("legend blocks", [round(w * W, 2) for w in widths], "in; room between them", round(gap * W, 2), "in")
assert gap > 0.03 / W, "the legend is wider than the panels"
x = span_left + pad_x
for legend, width in zip(legends, widths):
    legend.set_bbox_to_anchor((x, entries_top), transform=fig.transFigure)
    x += width + 2 * pad_x + gap
fig.canvas.draw()
for (name, members, _), legend in zip(groups, legends):
    if name is None:
        continue
    texts = [inv.transform_bbox(text.get_window_extent()) for text in legend.get_texts()]
    box = inv.transform_bbox(legend.get_window_extent())
    x0, x1 = box.x0 - pad_x, max(box.x1, max(b.x1 for b in texts)) + pad_x
    y0, y1 = min(b.y0 for b in texts) - pad_bottom, max(b.y1 for b in texts) + pad_top
    fig.patches.append(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.008", transform=fig.transFigure,
                                      facecolor=TINT[name], edgecolor="none", zorder=-1))
    fig.text((x0 + x1) / 2, y1 + 0.04 / H, {"aViT": "Ours"}.get(name, name), ha="center", va="bottom", fontsize=HEADER_PT)      # the name above the shading
# (e)'s own legend under it, ending where (e) ends, its last row level with the main legend's last row (the entries' text, not the
# shading)
fig.canvas.draw()
stage_legend = fig.legend([Patch(facecolor=c, edgecolor=SHEET) for c in STAGE_COLOURS], STAGES, loc="upper right", frameon=False,
                          fontsize=ENTRY_PT, handlelength=1.4, handletextpad=TEXT_PAD, labelspacing=ROWS, borderpad=0, borderaxespad=0,
                          bbox_to_anchor=((lefts[4] + WIDTHS[4]) / W, (bottom - UNDER - LEGEND_GAP - pad) / H))
fig.canvas.draw()
main_last = min(inv.transform_bbox(t.get_window_extent()).y0 for legend in legends for t in legend.get_texts())
for _ in range(2):
    drop = inv.transform_bbox(stage_legend.get_texts()[-1].get_window_extent()).y0 - main_last
    anchor = stage_legend.get_bbox_to_anchor().transformed(inv)
    stage_legend.set_bbox_to_anchor((anchor.x1, anchor.y1 - drop), transform=fig.transFigure)
    fig.canvas.draw()
off = (inv.transform_bbox(stage_legend.get_texts()[-1].get_window_extent()).y0 - main_last) * H
assert abs(off) < 0.003, f"(e)'s last legend row is {off:+.3f} in from the main legend's"
legend_gap = (inv.transform_bbox(stage_legend.get_window_extent()).x0 - span_right) * W
print(f"(e)'s legend starts {legend_gap:.2f} in right of the main legend")
# (e)'s device names down, so the bottom of their lower line is level with the bottom of the other panels' x-axis titles
target = inv.transform_bbox(axes[0].xaxis.label.get_window_extent()).y0
for _ in range(3):
    low = min(inv.transform_bbox(t.get_window_extent()).y0 for t in axes[4].get_xticklabels())
    axes[4].tick_params(axis="x", pad=axes[4].xaxis.get_major_ticks()[0].get_pad() + (low - target) * H * 72)
    fig.canvas.draw()
off = (min(inv.transform_bbox(t.get_window_extent()).y0 for t in axes[4].get_xticklabels()) - target) * H
assert abs(off) < 0.003, f"(e)'s device names end {off:+.3f} in from the x-axis titles"
out = (Path(sys.argv[1]) if len(sys.argv) > 1 else HERE) / "compute_pixels_memory_latency_theme"
fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
print("written", out.with_suffix(".pdf"), f"figure {W:.2f} x {H:.2f} in, gap between legend blocks {gap * W:.2f} in")
