"""Ours against CanViT-B on DAVIS horsejump-high, both with the canvas carried from frame to frame: pictures of three frames.

Reads a folder of pictures saved with the 3D viewer (viewers/teaser3d, "Save pictures to a folder"): one PNG per frame,
model and map, named frame<t>_after<k>glances_<row>_<map>.png, with info.json and metrics.csv. The paper's run: 19 frames, one
click a frame at the same place for both models. Ours: the 512 px model, 1 canvas update a glimpse, tiled tokens. CanViT-B:
the released weights fine-tuned on SA-V, two glimpses at each click (the whole scene, then a window of half the scene at the
click).
FRAMES as rows; for each, what each model read (CanViT-B, then ours), then the depth and the object mask decoded from
CanViT-B's, our and DINOv3's features, the pictures set close together on a square grid. All the writing is black. The
titles of the first two columns give each model's GFLOPs a frame (the glimpse and one read of the canvas), the mean over all
the frames of the run.
    python compose.py --export FOLDER [--frames 14,20,35] [--out NAME]
FOLDER holds the saved folder horsejump-high_*. Writes NAME.pdf and NAME.png next to this file, or at NAME if it is an
absolute path (default name: avit_vs_canvit_horsejump_carried)."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from PIL import Image

import paper_style as PS

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--export", required=True, help="the folder that holds the saved pictures' folder, horsejump-high_*")
ap.add_argument("--frames", default="14,20,35")
ap.add_argument("--out", default="avit_vs_canvit_horsejump_carried")
a = ap.parse_args()
FRAMES = [int(v) for v in a.frames.split(",")]
EXP = next(Path(a.export).glob("horsejump-high_*"))

R = list(csv.DictReader(open(EXP / "metrics.csv")))
info = json.load(open(EXP / "info.json"))
frames = sorted({int(r["frame"]) for r in R})
ROW = {"ours": "avit_carried", "canvit": "canvit_carried", "dinov3": "dinov3"}       # the viewer's names of the rows
KEYS = {"cos": "cosine_similarity_to_dinov3", "depth": "depth_error_vs_depth_anything", "iou": "mask_iou_vs_annotation", "gfl": "gflops_this_frame"}


def val(f, who, key):
    v = next(r[KEYS[key]] for r in R if int(r["frame"]) == f and r["row"] == ROW[who])
    return float(v) if v else None


glimpse = {f: int(next(r["after_glances"] for r in R if int(r["frame"]) == f)) for f in frames}
img = lambda f, who, col: Image.open(next(EXP.glob(f"frame{f:03d}_after*glances_{ROW[who]}_{col}.png"))).convert("RGB")

n = len(FRAMES)
# the pictures on an exact grid: square cells with the same gap between columns and between rows
GAP, LEFT, RIGHT, TOP, BOTTOM = 0.035, 0.40, 0.01, 0.36, 0.01          # inches: the gap, and the margins for the labels
CELL = (PS.W2 - LEFT - RIGHT - 7 * GAP) / 8
FW, FH = PS.W2, TOP + n * CELL + (n - 1) * GAP + BOTTOM
fig = plt.figure(figsize=(FW, FH))
cell_axes = lambda i, j: fig.add_axes([(LEFT + j * (CELL + GAP)) / FW, (BOTTOM + (n - 1 - i) * (CELL + GAP)) / FH, CELL / FW, CELL / FH])
gfl = lambda who: float(np.mean([val(g, who, "gfl") for g in frames]))            # GFLOPs a frame: the mean over every frame of the run
RULE_INSET = 0.04                                      # inches: how far each end of a group heading's rule stops short of the pictures' edge
TEACHER = "DINOv3 (teacher)"                           # DINOv3 on the whole frame is the reference: both models are trained to predict its features
# a column: whose picture, which map, the title over it, and (first two columns) the model's name set a line above, level with the group headings:
# "CanViT-B, 32.6 GFLOPs" on one line is wider than its picture
OURS = "Ours"                                          # aViT is "Ours" in the paper's comparisons
COLS = [("canvit", "input", f"{gfl('canvit'):.1f} GFLOPs", "CanViT-B"), ("ours", "input", f"{gfl('ours'):.1f} GFLOPs", OURS),
        ("canvit", "depth", "CanViT-B", None), ("ours", "depth", OURS, None), ("dinov3", "depth", TEACHER, None),
        ("canvit", "mask", "CanViT-B", None), ("ours", "mask", OURS, None), ("dinov3", "mask", TEACHER, None)]
titles = []
for i, f in enumerate(FRAMES):
    for j, (who, col, head, name) in enumerate(COLS):
        ax = cell_axes(i, j)
        ax.imshow(img(f, who, col), interpolation="none", aspect="auto")      # the saved pictures' own pixels: the PDF then holds each picture at full size
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.5); sp.set_edgecolor("0.3")
        if i == 0:
            titles.append((ax, ax.set_title(head, fontsize=7, pad=2.5, color="black")))
        if j == 0:
            ax.set_ylabel(f"Frame {f}\nglimpse {glimpse[f]}", fontsize=7, labelpad=3, color="black")
# group headings over the depth and mask columns
for (j0, j1, label) in ((2, 4, "Depth decoded from the features"), (5, 7, "Object mask decoded from the features")):
    b0, b1 = fig.axes[j0].get_position(), fig.axes[j1].get_position()
    y = b0.y1 + 0.19 / FH
    th = fig.text((b0.x0 + b1.x1) / 2, y + 0.01 / FH, label, ha="center", va="bottom", fontsize=7.5, color="black")
    # a rule under each group heading, over the three columns it covers, each end drawn in by RULE_INSET, so the rule is a
    # little shorter than the three columns
    fig.add_artist(plt.Line2D([b0.x0 + RULE_INSET / FW, b1.x1 - RULE_INSET / FW], [y, y], color="0.5", lw=0.5))
fig.canvas.draw()
rend = fig.canvas.get_renderer()                       # the names over the first two columns: on the group headings' baseline
base = (th.get_window_extent(rend).y0 + rend.get_text_width_height_descent(th.get_text(), th.get_fontproperties(), ismath=False)[2]) / fig.bbox.height
for j, (who, col, head, name) in enumerate(COLS):
    if name:
        b = fig.axes[j].get_position()
        titles.append((fig.axes[j], fig.text((b.x0 + b.x1) / 2, base, name, ha="center", va="baseline", fontsize=7.5, color="black")))
fig.canvas.draw()                                      # a title wider than its picture would run into its neighbour: say so
for ax, t in titles:
    w, room = t.get_window_extent().width, ax.get_window_extent().width
    if w > room:
        print(f"title too wide: {t.get_text()!r} {w / room:.2f} of its column")

fig.savefig(HERE / f"{a.out}.pdf", bbox_inches="tight", pad_inches=0.01, dpi=600)
fig.savefig(HERE / f"{a.out}.png", bbox_inches="tight", pad_inches=0.01, dpi=600)     # 600 dpi: a picture's 512 px are kept (0.85 in wide)
plt.close(fig)
print("frames", FRAMES, "->", HERE / a.out)
