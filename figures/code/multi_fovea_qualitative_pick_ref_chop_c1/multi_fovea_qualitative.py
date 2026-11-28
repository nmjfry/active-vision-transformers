"""Qualitative figure of the multi-fovea experiment: a few NYUv2 test objects, each with the token boxes of three kinds of
input and the masks STT-B and our model give from them, beside the ground truth.

One row per object. Columns:
  ground truth    the object's mask (white outline, light fill) and its fixations: the centre of mass (cross) and the three
                  pixels of the mask drawn with the fixed seed (dots)
  single fovea    the boxes of one fixation's pattern at the centre of mass; STT-B's mask; our mask
  overlapping foveas   the 4 fixations' full patterns in one pass ("separate"); STT-B with each token at its own slot's
                  position, overlaps resolved by the finest token; ours through the per-token path
  multi-fovea tiling   one tiling of the frame for the 4 fixations ("tile64"); STT-B with each box at the nearest pattern
                  slot (of any side) relative to the nearest fixation, the more favourable of the two rules tried; ours
                  through the per-token path
Each mask is drawn over the image in one colour for both models, with the ground truth's outline in white and the IoU in
the corner. Boxes are drawn where they lie in the scene (parts outside it are cut off), each in the colour of its side, the
level of foveation (16, 32, 64, 96 or 128 px; mf_figstyle.LEVEL_COLOUR), with a key under the figure.

Data: data/qualitative_s<S>[_<tag>].npz, made by experiments/multi_fovea/figures/make_qualitative_data.py from the masks
that experiments/multi_fovea/mf_run.py --save-preds keeps. Our model: the 512 px model at 1 canvas update a glimpse, with the
NYUv2 mask head of the centre-of-mass experiment prompted at the centre of mass. The file here, data/qualitative_s512_pick.npz
(--scene 512 --data-tag pick), holds the paper's three rows: the table, a hand-picked refrigerator and the window. The
refrigerator was chosen to show STT-B's failure where ours does well; these rows are not typical.

The paper's figure:
    python multi_fovea_qualitative.py --scene 512 --model ours512 --data-tag pick --no-iou --style ref --chop --rules \
        --contrast 1 --outdir OUT       -> OUT/multi_fovea_qualitative_pick_ref_chop_c1.{pdf,png}

Options:
  --rows 1,3,4   keep only these rows (counted from 1); the file name gains _rows134
  --data-tag T   other objects: reads data/qualitative_s<S>_T.npz; the file name gains _T
  --no-iou       leave the IoU off the masks
  --gflops header   under each method's column header, its mean cost over all objects of the benchmark (the gflops column
                 of ../results/summary_s<S>.csv, which is not in this folder); the file name gains _gflops
  --gflops panel    each mask's own cost in its panel (upper left, or above the IoU when the object lies in the upper part
                 of the panel); the file name gains _gflopspanel. From the panel's token count N and the fits of
                 ../results/flops_s<S>.json (a + b N + c N^2), which is not in this folder
  In both, STT-B's single fovea is the released model's pass over all 172 tokens (it masks the tokens outside the scene and
  does not drop them); STT-B's joint sets and ours use the N tokens inside the scene. STT-B's cost includes its mask
  decoder; ours is the encoder and canvas plus the read-out, without the mask head.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))   # paperstyle.py and mf_figstyle.py beside this file
import paperstyle as ps  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import patheffects  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

from matplotlib.colors import to_hex, to_rgb  # noqa: E402

from mf_figstyle import LEVEL_COLOUR, OURS_MASK, STT_MASK  # noqa: E402

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--scene", type=int, default=512)
ap.add_argument("--model", default="ours512")
ap.add_argument("--n", type=int, default=4)
ap.add_argument("--rows", default="", help="rows to keep, counted from 1, e.g. 1,3,4 (default: all)")
ap.add_argument("--no-iou", action="store_true", help="no IoU written on the masks (the file name does not change)")
ap.add_argument("--stt-mask", default="", help="colour of STT-B's mask (default: mf_figstyle.STT_MASK)")
ap.add_argument("--ours-mask", default="", help="colour of our mask (default: mf_figstyle.OURS_MASK)")
ap.add_argument("--spotlight", action="store_true", help="no fill: the mask keeps the photograph's colours, the rest is dimmed grey")
ap.add_argument("--suffix", default="", help="added to the file name (for trying variants)")
ap.add_argument("--data-tag", default="", help="read data/qualitative_s<S>_<tag>.npz (other objects); the file name gains _<tag>")
ap.add_argument("--gflops", choices=("header", "panel"), default=None, help="mean cost in the column headers, or each mask's cost in its panel")
ap.add_argument("--chop", action="store_true", help="token panels: the image cut into the boxes on a black backdrop, each piece shrunk slightly; the file name gains _chop")
ap.add_argument("--chop-gap", type=float, default=4.0, help="with --chop: the space between neighbouring boxes, px of the 480 px panel (at most 0.3 of a box's side)")
ap.add_argument("--style", choices=("ref",), default=None, help="ref: the look of the horsejump figure (see STYLE below); the file name gains _ref")
ap.add_argument("--contrast", type=float, default=0.55, help="contrast kept in the photographs of the ground-truth and mask panels (0.55: the washed look that sets the masks off; 1: the photograph as it is); other values add _c<value> to the file name")
ap.add_argument("--rules", action="store_true", help='a rule under each group title, as in the horsejump figure: 0.5 pt, grey 0.5, each end 0.04 in short of the group; the file name does not change')
ap.add_argument("--ours-label", default="Ours (DINOv3)", help="column header of our model")
ap.add_argument("--outdir", default="", help="folder to write the figure to (default: beside this file)")
a = ap.parse_args()
# --style ref, off by default: the look of the horsejump figure (../avit_vs_canvit_horsejump_carried/compose.py):
#   - a thin dark grey rim around every picture (0.5 pt, "0.3");
#   - all the writing black (the token counts on the pictures: black with a white edge);
#   - the box colours in reverse order over the sizes (16 px sky blue ... 128 px yellow);
#   - both masks in that figure's mask colour, #f97777 (unless --stt-mask / --ours-mask are given);
#   - every picture enlarged 2 times (480 -> 960 px, Lanczos; 3 times gave a 28 MB PDF) and put in the PDF at its own pixels; the PNG at 900 dpi.
STYLE = a.style
if STYLE == "ref":
    LEVEL_COLOUR = dict(zip(LEVEL_COLOUR, list(LEVEL_COLOUR.values())[::-1]))
    # then the 16 px and 64 px colours change places, and the 16 px boxes take a light pink that leans towards magenta,
    # #ffb0dd, lighter and bluer than the masks' pink-red (#f97777). So: 16 pink, 32 lavender, 64 sky blue, 96 light
    # orange, 128 yellow.
    LEVEL_COLOUR[16], LEVEL_COLOUR[64] = "#ffb0dd", LEVEL_COLOUR[16]
    STT_MASK = OURS_MASK = "#f97777"
    plt.rcParams.update({"text.color": "black", "axes.labelcolor": "black"})
INK = "black" if STYLE == "ref" else "0.3"
UP = 2 if STYLE == "ref" else 1
TRIM = 8                                      # --style ref: px of the 480 px square left out of view on every side
S, NM, NF = a.scene, a.model, a.n
D = np.load(HERE / (f"data/qualitative_s{S}" + (f"_{a.data_tag}" if a.data_tag else "") + ".npz"))
META = json.loads(str(D["meta"]))
ROWS = [int(r) for r in a.rows.split(",")] if a.rows else []
if ROWS:
    META = [META[r - 1] for r in ROWS]
FLOPS = json.loads((HERE.parent / f"results/flops_s{S}.json").read_text()) if a.gflops == "panel" else None
MEAN = {}                                                     # (method, n) -> mean GFLOPs over all objects
if a.gflops == "header":
    with open(HERE.parent / f"results/summary_s{S}.csv") as f:
        MEAN = {(r["method"], int(r["n"])): float(r["gflops"]) for r in csv.DictReader(f)}
HEAD = 0.455 if a.gflops == "header" else 0.36                # height of the header band, in
KEY = 0.2                                                     # height of the band under the panels for the key of box sides, in


def cost(method, n_tokens):
    """GFLOPs of the pass that gave this mask (see the docstring)."""
    if method == "stt_ref":
        return FLOPS["stt_all172"]
    f = FLOPS["stt" if method.startswith("stt") else NM]
    c0, c1, c2 = f["fit"]
    return c0 + c1 * n_tokens + c2 * n_tokens ** 2 + f.get("readout", 0.0)

FS = 7
STT_C, OURS_C = np.array(to_rgb(a.stt_mask or STT_MASK)), np.array(to_rgb(a.ours_mask or OURS_MASK))
GROUPS = [   # title, box key, box colour (None: by the box's side), STT method, ours method, n
    ("Single fovea", ("single", 1), None, "stt_ref", f"{NM}_single", 1),
    (f"Overlapping foveas ({NF} fixations)", ("separate", NF), None, "stt_joint_separate", f"{NM}_joint_separate", NF),
    (f"Multi-fovea tiling ({NF} fixations)", ("tile64", NF), None, "stt_joint_tile64_nearest", f"{NM}_joint_tile64", NF),
]


def erode(m, it=2):
    for _ in range(it):
        p = np.pad(m, 1, constant_values=False)
        m = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return m


def dim(img):
    return img.astype(np.float32) / 255 * a.contrast + (1 - a.contrast) * 0.5   # default 0.55: pulled towards mid grey


def overlay(img, m, gt, colour):
    if a.spotlight:
        f = img.astype(np.float32) / 255
        out = np.repeat(0.38 * f.mean(axis=2, keepdims=True) + 0.10, 3, axis=2)
        out[m] = f[m]
        out[gt & ~erode(gt)] = 1.0
        return out
    out = dim(img)
    if STYLE == "ref":
        # Laying the mask over the dimmed photograph made its red grey; here it lies over the photograph itself, lightened,
        # so the red is cleaner and paler. The key's
        # swatch is measured from the pixels drawn, so it follows.
        f = img.astype(np.float32) / 255
        out[m] = 0.3 * (0.5 * f[m] + 0.5) + 0.7 * colour
    else:
        out[m] = 0.4 * out[m] + 0.6 * colour
    out[gt & ~erode(gt)] = 1.0
    return out


def show(ax, im):
    if im.shape[0] != 480:                       # --chop: already enlarged
        ax.imshow(im, interpolation="none", extent=(0, 480, 480, 0))
    elif UP > 1:                                   # enlarged here, then drawn pixel for pixel: the PDF holds the full picture
        from PIL import Image
        u8 = (np.clip(im, 0, 1) * 255).round().astype(np.uint8) if im.dtype != np.uint8 else im
        im = np.asarray(Image.fromarray(u8).resize((480 * UP, 480 * UP), Image.LANCZOS))
        ax.imshow(im, interpolation="none", extent=(0, 480, 480, 0))
    else:
        ax.imshow(im, interpolation="lanczos")
    ax.set_xlim(0, 480)
    ax.set_ylim(480, 0)
    if STYLE == "ref":
        ax.set_aspect("auto")                    # the cell is square: the picture fills it exactly
        # NYUv2's frames have a white border, 6 rows at the top and 6 at the bottom of the square (none at the sides, which
        # the square cuts off); it showed as a pale strip inside the rim. The view leaves out 8 px on every side, so that
        # the picture stays square. Only the drawing: the models were run on the whole square, border included.
        ax.set_xlim(TRIM, 480 - TRIM)
        ax.set_ylim(480 - TRIM, TRIM)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        if STYLE == "ref":
            s.set_visible(True); s.set_linewidth(0.5); s.set_edgecolor("0.3")
        else:
            s.set_visible(False)


def note(ax, text, avoid=None, top=False, lift=False):
    """A label in a corner of the panel: the lower left, or, when a point of avoid (480 px coordinates) lies there, the
    first of the upper left, upper right and lower right corners that holds none."""
    x, y, ha, va = (0.04, 0.955, "left", "top") if top else (0.04, 0.185 if lift else 0.045, "left", "bottom")
    if avoid is not None:
        u, v = avoid[:, 0] / 480.0, 1 - avoid[:, 1] / 480.0
        for x, y, ha, va in ((0.04, 0.045, "left", "bottom"), (0.04, 0.955, "left", "top"), (0.96, 0.955, "right", "top"),
                             (0.96, 0.045, "right", "bottom")):
            inx = (u < 0.68) if ha == "left" else (u > 0.32)
            iny = (v < 0.24) if va == "bottom" else (v > 0.76)
            if not (inx & iny).any():
                break
    t = ax.text(x, y, text, transform=ax.transAxes, fontsize=6.5, color="black" if STYLE == "ref" else "white", ha=ha, va=va)
    t.set_path_effects([patheffects.withStroke(linewidth=0.9 if STYLE == "ref" else 1.4, foreground="white" if STYLE == "ref" else "0.1")])


def boxes(ax, bx, colour):
    k = 480.0 / S
    segs, cols_ = [], []
    for x0, y0, s in sorted(bx.tolist(), key=lambda b: -b[2]):          # coarse boxes first, so the fine ones lie on top
        x1, y1 = x0 + s, y0 + s
        segs += [[(x0 * k, y0 * k), (x1 * k, y0 * k)], [(x1 * k, y0 * k), (x1 * k, y1 * k)],
                 [(x1 * k, y1 * k), (x0 * k, y1 * k)], [(x0 * k, y1 * k), (x0 * k, y0 * k)]]
        cols_ += [colour or LEVEL_COLOUR[int(s)]] * 4
    ax.add_collection(LineCollection(segs, colors=cols_, linewidths=0.3 if len(bx) < 250 else 0.22, alpha=0.9,
                                     rasterized=STYLE == "ref"))          # see chopped()


def chopped(img, bx, up=3):
    """--chop (off by default): the image chopped into the boxes, a black picture in which every box holds
    its own piece of the image, shrunk about the box's centre by the gap (half of it on every side). Coarse boxes first, so
    fine ones lie on top where patterns overlap; a box's part outside the scene is black. Returns the picture (480 * up px)
    and the shrunk boxes' outlines, coloured by side, in 480 px coordinates."""
    from PIL import Image
    k, n = 480.0 / S, 480 * up
    src = Image.fromarray(img)
    out = Image.new("RGB", (n, n), (0, 0, 0))
    segs, cols_ = [], []
    for x0, y0, s in sorted(bx.tolist(), key=lambda b: -b[2]):
        side = s * k
        d = min(a.chop_gap / 2, 0.15 * side)
        X0, Y0, X1, Y1 = [int(round(v * up)) for v in (x0 * k + d, y0 * k + d, x0 * k + side - d, y0 * k + side - d)]
        piece = src.crop(tuple(int(round(v)) for v in (x0 * k, y0 * k, x0 * k + side, y0 * k + side)))    # outside the image: black
        out.paste(piece.resize((X1 - X0, Y1 - Y0), Image.LANCZOS), (X0, Y0))
        x0_, y0_, x1_, y1_ = X0 / up, Y0 / up, X1 / up, Y1 / up
        segs += [[(x0_, y0_), (x1_, y0_)], [(x1_, y0_), (x1_, y1_)], [(x1_, y1_), (x0_, y1_)], [(x0_, y1_), (x0_, y0_)]]
        cols_ += [LEVEL_COLOUR[int(s)]] * 4
    # rasterized: in the PDF the outlines are part of a 600 dpi picture, not vector hairlines. A PDF viewer draws a vector
    # line at least one screen pixel wide, so at a small zoom the 0.12 pt outlines came out several times too thick and
    # the panels looked cluttered; as pixels they shrink with the page.
    return np.asarray(out), LineCollection(segs, colors=cols_, linewidths=0.12, rasterized=True)


def fixations(ax, fx, n, size=1.0):
    ax.plot(fx[1:n, 0], fx[1:n, 1], ls="none", marker="o", markersize=2.2 * size, markerfacecolor="white",
            markeredgecolor="0.1", markeredgewidth=0.4, zorder=5)
    ax.plot(fx[:1, 0], fx[:1, 1], ls="none", marker="P", markersize=3.6 * size, markerfacecolor="white", markeredgecolor="0.1",
            markeredgewidth=0.4, zorder=6)


rows = len(META)
SEEN = []
gap = 0.07
wr = [1, gap, 1, 1, 1, gap, 1, 1, 1, gap, 1, 1, 1]
unit = ps.TWO_COL / sum(wr)
fig = plt.figure(figsize=(ps.TWO_COL, unit * rows * 1.035 + HEAD + KEY))
gs = fig.add_gridspec(rows, len(wr), width_ratios=wr, wspace=0.03, hspace=0.03, left=0.022, right=0.999, top=1 - HEAD / fig.get_figheight() + 0.012,
                      bottom=KEY / fig.get_figheight() + 0.002)
cols = [0, 2, 3, 4, 6, 7, 8, 10, 11, 12]
cell = lambda r, c: fig.add_subplot(gs[r, c])
if STYLE == "ref":
    # An exact grid, as compose.py of the horsejump figure: square cells
    # with one gap between all columns and all rows. The grid above gives cells slightly taller than wide and a wider gap
    # between the groups; the square picture then left a strip of white inside the rim at the top and bottom.
    GAP, LEFT, RIGHT = 0.035, 0.022 * ps.TWO_COL, 0.001 * ps.TWO_COL                # in
    CELL = (ps.TWO_COL - LEFT - RIGHT - 9 * GAP) / 10
    FH = HEAD + KEY + rows * CELL + (rows - 1) * GAP - 0.03
    fig.set_size_inches(ps.TWO_COL, FH)
    cell = lambda r, c: fig.add_axes([(LEFT + cols.index(c) * (CELL + GAP)) / ps.TWO_COL,
                                      (KEY + 0.005 + (rows - 1 - r) * (CELL + GAP)) / FH, CELL / ps.TWO_COL, CELL / FH])
top_axes = {}
for r, m in enumerate(META):
    i = m["obj"]
    img, gt, fx = D[f"img|{i}"], D[f"gt|{i}"], D[f"fix480|{i}"]
    ax = cell(r, 0)
    g = dim(img)
    g[gt] = 0.45 * g[gt] + 0.55
    g[gt & ~erode(gt)] = 1.0
    show(ax, g)
    fixations(ax, fx, 4)
    ax.set_ylabel({"refridgerator": "refrigerator"}.get(m["name"], m["name"]), fontsize=FS, labelpad=2)  # NYUv2's spelling
    if r == 0:
        top_axes[0] = ax
    for gi, (title, bkey, bcol, m_stt, m_ours, n) in enumerate(GROUPS):
        c0 = cols[1 + 3 * gi]
        ax = cell(r, c0)
        if a.chop:
            pic, outlines = chopped(img, D[f"boxes|{bkey[0]}|{bkey[1]}|{i}"])
            show(ax, pic)
            ax.add_collection(outlines)
        else:
            show(ax, dim(img) * 0.8)
            boxes(ax, D[f"boxes|{bkey[0]}|{bkey[1]}|{i}"], bcol)
        fixations(ax, fx, n, 0.8)
        note(ax, f"{m['tokens'][f'{m_ours}|{n}']} tokens", avoid=fx[:n])
        if r == 0:
            top_axes[c0] = ax
        for j, (meth, colour) in enumerate(((m_stt, STT_C), (m_ours, OURS_C))):
            ax = cell(r, c0 + 1 + j)
            ov = overlay(img, D[f"mask|{meth}|{n}|{i}"], gt, colour)
            SEEN.append(ov[D[f"mask|{meth}|{n}|{i}"] & ~(gt & ~erode(gt))])       # the mask's pixels as drawn, for the key
            show(ax, ov)
            if not a.no_iou:
                note(ax, f"IoU {m['iou'][f'{meth}|{n}']:.2f}")
            if a.gflops == "panel":
                high = bool(gt[:int(0.24 * 480), :int(0.9 * 480)].any())   # the object reaches the upper band: the cost goes
                note(ax, f"{cost(meth, m['tokens'][f'{m_ours}|{n}']):.1f} GFLOPs", top=not high, lift=high)   # above the IoU instead
            if r == 0:
                top_axes[c0 + 1 + j] = ax
fig.canvas.draw()
inv = fig.transFigure.inverted()
pos = {c: ax.get_position() for c, ax in top_axes.items()}
y_sub = pos[0].y1 + 0.006
y_name = y_sub + (HEAD - 0.36) / fig.get_figheight()             # the names' line; with costs, these go on the line below
y_grp = y_name + 0.115 / fig.get_figheight()
fig.text((pos[0].x0 + pos[0].x1) / 2, y_sub, "Ground truth,\nfixations", fontsize=FS, ha="center", va="bottom", linespacing=0.95)
for gi, (title, _, _, m_stt, m_ours, n) in enumerate(GROUPS):
    c0 = cols[1 + 3 * gi]
    for c, lab, meth in ((c0, "tokens", None), (c0 + 1, "STT-B", m_stt), (c0 + 2, a.ours_label, m_ours)):
        fig.text((pos[c].x0 + pos[c].x1) / 2, y_name, lab, fontsize=FS, ha="center", va="bottom")
        if MEAN and meth:
            fig.text((pos[c].x0 + pos[c].x1) / 2, y_sub, f"{MEAN[(meth, n)]:.1f} GFLOPs", fontsize=6.3, color=INK, ha="center",
                     va="bottom")
    x0, x1 = pos[c0].x0, pos[c0 + 2].x1
    fig.text((x0 + x1) / 2, y_grp + 0.012, title, fontsize=8, ha="center", va="bottom")
    # --style ref: the rule under a group's title
    # spans the middle 60% of the group at 0.3 pt, in place of its whole width at 0.6 pt
    ins = 0.2 * (x1 - x0) if STYLE == "ref" else 0.0
    if STYLE != "ref":       # --style ref: no rule under the group titles
        fig.add_artist(plt.Line2D([x0, x1], [y_grp + 0.004, y_grp + 0.004], color="0.3", lw=0.6))
    if a.rules:      # as the horsejump figure's rules
        cut = 0.04 / fig.get_figwidth()
        fig.add_artist(plt.Line2D([x0 + cut, x1 - cut], [y_grp + 0.004, y_grp + 0.004], color="0.5", lw=0.5))
key = [plt.Line2D([], [], ls="none")] + [plt.Line2D([], [], ls="none", marker="s", markersize=4.6, markerfacecolor=c,
                                                    markeredgecolor="0.35", markeredgewidth=0.3) for c in LEVEL_COLOUR.values()]
key_labels = ["Token box side:"] + [f"{s} px" for s in LEVEL_COLOUR]
if STYLE == "ref":      # a "Predicted mask" swatch before the box sides' key, in the masks' red as drawn.
    # The masks are drawn at 0.6 over the dimmed photograph, so they look duller than the mask colour itself; the swatch
    # takes the median colour of all the mask pixels as drawn in this figure.
    from matplotlib.patches import Patch
    drawn = np.median(np.concatenate(SEEN), axis=0)   # the median: the mean is pulled down by the few dark mask pixels
    print("mask colour as drawn:", to_hex(drawn))
    key = [plt.Line2D([], [], ls="none"), Patch(facecolor=drawn, edgecolor="0.35", linewidth=0.3)] + key
    key_labels = ["Predicted mask:", " "] + key_labels
fig.legend(key, key_labels, loc="lower center", ncol=len(key), frameon=False,
           fontsize=6.5, handletextpad=0.15, columnspacing=1.3, borderaxespad=0, bbox_to_anchor=(0.5, 0.012 / fig.get_figheight()))
out = (Path(a.outdir) if a.outdir else HERE) / (("multi_fovea_qualitative" if (S, NM) == (512, "ours512") else f"multi_fovea_qualitative_{NM}") +
              (f"_{a.data_tag}" if a.data_tag else "") + ("_rows" + "".join(str(r) for r in ROWS) if ROWS else "") + {None: "", "header": "_gflops", "panel": "_gflopspanel"}[a.gflops] + ("_ref" if STYLE else "") + ("_chop" if a.chop else "") + (f"_c{a.contrast:g}" if a.contrast != 0.55 else "") + a.suffix)
if STYLE == "ref":
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.01, dpi=600)
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", pad_inches=0.01, dpi=900)
else:
    ps.save(fig, out)
print("wrote", out.with_suffix(".pdf"))
