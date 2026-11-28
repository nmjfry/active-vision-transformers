"""Helpers of the multi-fovea figures. The style is the paper's shared module, paperstyle.py (imported by each
script, not edited). This file adds the colours of the kinds of input and one placement helper.

Colours of the kinds of input, the same in every figure of this folder (the repository's Paired colours, see below): blue
for one fovea a pass (the models' ordinary use), red for overlapping foveas in one pass, green for one multi-fovea tiling in
one pass, orange for the single fovea. Every series also has its own marker and dash, and the numbers are in the result
tables.

place_better puts paperstyle's "higher is better" arrow at the first place, by the left or right edge, where the arrow and its
text cover no line, marker or label of the panel.
"""
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2] / "shared"))   # experiments/shared/paperstyle.py
import paperstyle as ps  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_hex  # noqa: E402

# Paired 1, 5, 3 and 7. One colour per kind of input, the same in every figure of this folder.
ONE_PASS, OVERLAP, TILING, SINGLE = (to_hex(ps.PAIRED[i]) for i in (1, 5, 3, 7))  # blue, red, green, orange
# The token boxes of the qualitative figures: the light shade of each kind's colour (Paired 4 and 2), since the full red and
# green are too bright as a mesh of boxes over a photograph
OVERLAP_BOX, TILING_BOX = (to_hex(ps.PAIRED[i]) for i in (4, 2))
# In the qualitative figures every token box is coloured by its side, the level of foveation: a light ramp from warm at
# the fovea to cool at the coarsest ring, each colour light enough to show on the dimmed photograph. OVERLAP_BOX and
# TILING_BOX are not used there.
LEVEL_COLOUR = {16: "#ffe66d", 32: "#ffb86b", 64: "#ff8fa3", 96: "#c7a6ff", 128: "#8ecbff"}  # box side in px -> colour
# Mask colour of the qualitative figures: one teal for both models, a hue the box ramp does not use.
STT_MASK = OURS_MASK = "#2a9d8f"


def place_better(ax, direction, length=0.3, prefer=("left", "right"), margin=0.025):
    """ps.better(ax, direction, loc, span) at the first free place: candidate arrows of the given length (axes fraction) by
    the left or the right edge, centred from the middle outwards; a place is free if the box of the arrow and its text holds
    no sample of any line of the panel (data and reference lines), no annotation and stays inside the axes. Call it after
    tight_layout (the text's size in axes fraction depends on the panel's size). Returns (loc, span)."""
    fig = ax.figure
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = ax.transAxes.inverted()
    pts = []
    for ln in ax.get_lines():
        d = ln.get_transform().transform(np.asarray(ln.get_xydata(), float))
        if len(d) == 1:
            pts.append(d)
        for a, b in zip(d[:-1], d[1:]):
            pts.append(a + np.linspace(0, 1, 40)[:, None] * (b - a))
    pts = inv.transform(np.concatenate(pts)) if pts else np.zeros((0, 2))
    boxes = [inv.transform(t.get_window_extent(r).get_points()) for t in ax.texts]
    t = ax.text(0, 0, f"{direction} is better", fontsize=6.5, transform=ax.transAxes)
    bb = inv.transform(t.get_window_extent(r).get_points())
    t.remove()
    tw, th = bb[1, 0] - bb[0, 0], bb[1, 1] - bb[0, 1]
    centres = [0.5 + s * k for k in np.arange(0, 0.45, 0.025) for s in (1, -1)]
    for L in (length, 0.8 * length, 0.6 * length):
        for loc in prefer:
            x0, x1 = (0.04 - margin, 0.065 + tw + margin) if loc == "left" else (0.935 - tw - margin, 0.96 + margin)
            for c in centres:
                y0, y1 = c - L / 2, c + L / 2
                if y0 < 0.03 or y1 > 0.97:
                    continue
                Y0, Y1 = min(y0, c - th / 2) - margin, max(y1, c + th / 2) + margin
                inside = (pts[:, 0] > x0) & (pts[:, 0] < x1) & (pts[:, 1] > Y0) & (pts[:, 1] < Y1)
                hit = any(b[0, 0] < x1 and b[1, 0] > x0 and b[0, 1] < Y1 and b[1, 1] > Y0 for b in boxes)
                if not inside.any() and not hit:
                    span = (y0, y1) if direction == "higher" else (y1, y0)
                    ps.better(ax, direction, loc=loc, span=span)
                    return loc, span
    print(f"place_better: no free place in {ax.get_title()!r}; put by hand", flush=True)
    ps.better(ax, direction)
    return None
