#!/usr/bin/env python3
"""The paper's figure style. Every figure uses it, so the figures read as one set: the same font, sizes, lines, axes and
marks, and the same colour for the same model everywhere. This module applies the style's rules.

    import paperstyle as ps                       # put this folder on sys.path first
    ps.use()                                      # the style's rcParams, the font (fonts/), legend swatches
    fig, ax = ps.paper_figure("fig:zoom_rope", 2.0)   # drawn at the width LaTeX places it at (PLACED), so scale 1
    ax.plot(x, y, **ps.line("aViT-20k"))         # the model's colour and marker, and its name as the label
    ps.reference(ax, 48.7)                        # DINOv3 or a threshold: a dashed grey line
    ps.value_axis(ax, "mIoU", better="higher")    # the y label says which way is better
    ps.save(fig, __file__)                        # <script>.pdf and <script>.png (300 DPI) next to the script

The settings matplotlib can hold are rc_sections(); `python paperstyle.py --mplstyle` writes them to
paperstyle.mplstyle for plt.style.use(), and use() warns when that file is out of date. The style's choices are read
from style.json (the tokens, TOKENS), palette.json (the model colours) and palette_edits.json (colours picked by hand).
"""
from __future__ import annotations

import functools
import glob
import os
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STYLE = HERE / "paperstyle.mplstyle"

# ------------------------------------------------------------------------------------------------------------ sizes
COLUMN = 3.25                 # CVPR \columnwidth, inches
TEXT = 6.875                  # CVPR \textwidth, inches
WIDTHS = {"column": COLUMN, "text": TEXT}
DPI = 300                     # the PNG
# Text sizes match the paper's text: CVPR is a 10 pt article in Times with captions in \small (9 pt)
# and sub-captions in \footnotesize (8 pt) (cvpr.sty). Labels, ticks, legends and panel titles are the caption's size,
# stamps and notes the sub-caption's. They print at these sizes because every figure is drawn at the width LaTeX places
# it at (paper_figure(), from the paper's \includegraphics), so LaTeX scales it by 1.
PAPER_PT = {"body": 10, "caption": 9, "subcaption": 8, "scriptsize": 7}
# The type scale: a few kinds of text, each the same printed size in every figure. It follows
# matplotlib's default hierarchy (titles "large", labels "medium", ticks "small", about 1.2 : 1 : 0.83) on the 10 pt CVPR
# template's own sizes of Times, never under MIN_PT, the smallest the paper prints (\scriptsize): the printed sizes,
# since every figure is drawn at the width LaTeX places it at (scale 1).
MIN_PT = PAPER_PT["scriptsize"]
TYPE = {
    "title": PAPER_PT["caption"],          # 9 pt: panel titles, group headers (matplotlib "large"; the paper's captions)
    "label": PAPER_PT["subcaption"],       # 8 pt: axis labels ("medium"; the paper's sub-captions)
    "legend": PAPER_PT["subcaption"],      # 8 pt: legends, keys
    "block": PAPER_PT["subcaption"],       # 8 pt: the text of diagram blocks, row and column labels of picture grids
    "tick": MIN_PT,                        # 7 pt: tick labels ("small")
    "annotation": MIN_PT,                  # 7 pt: values on bars, direct labels, the "better" arrow's label
    "stamp": MIN_PT,                       # 7 pt: text on pictures (stamps)
    "note": MIN_PT,                        # 7 pt: secondary notes (section references, sub-lines of blocks)
}
SIZE = {"title": TYPE["title"], "text": TYPE["label"], "small": TYPE["tick"]}   # the three most used, by their old names

# ------------------------------------------------------------------------------------------------------------ font
FONT = "TeX Gyre Termes"
FALLBACK = "STIXGeneral"      # ships with matplotlib; Times-like
FONT_DIRS = [
    str(HERE / "fonts"),
    "/usr/local/texlive/*/texmf-dist/fonts/opentype/public/tex-gyre",              # TeX Live on macOS and Linux
    "/Library/TeX/Root/texmf-dist/fonts/opentype/public/tex-gyre",                 # MacTeX's link
    "/usr/share/texlive/texmf-dist/fonts/opentype/public/tex-gyre",                # Debian and Ubuntu packages
    "/usr/share/texmf/fonts/opentype/public/tex-gyre",
    "/usr/share/fonts/opentype/tex-gyre",                                          # fonts-texgyre
    os.path.expanduser("~/Library/Fonts"),
    os.path.expanduser("~/.local/share/fonts"),
]

# ------------------------------------------------------------------------------------------------------------ colours
INK = "#262626"               # text
INK_2 = "#595959"             # secondary text
AXIS = "#4d4d4d"              # the x and y axes, their ticks, the "better" arrow (0.3 grey)
FRAME = "#999999"             # image panel frames, colourbar outlines, swatch strips
GRID = "#e6e6e6"              # gridlines, for a figure that turns them on (the style has none)
SHEET = "#ffffff"             # background
REFERENCE = "#4d4d4d"         # DINOv3: dashed lines, stars
FIXATION = "#e31a1c"          # fixations and glimpse order on images
SHADES = ("#595959", "#c8c8c8")   # shade_legend: what dark and light mean when the colours are the models

# The colormap the model colours are extracted from. PAPERSTYLE_CMAP overrides it for one run.
CMAP = os.environ.get("PAPERSTYLE_CMAP", "thermal")    # the default: cmocean's thermal
# The colormaps the model colours can be extracted from, all perceptually uniform (colormap()).
# Paired, a qualitative palette with no colormap, is no longer a choice; palette.json may
# still hold its colours until another is chosen, and _samples() still reads it.
CMAPS = {                     # name -> (lo, hi): the stretch sampled evenly, leaving out ends too dark or too pale on
                              # white; or a list: the places themselves, one per slot
    "thermal": (0.06, 1.0),  # cmocean's thermal (cmaps/, MIT, K. Thyng): navy, purple, red, orange, yellow
    "lipari": (0.12, 1.0),   # Crameri's scientific colour maps (cmaps/, MIT): dark blue, purple, red, sand
    "batlow": (0.08, 1.0),
    "navia": (0.10, 1.0),
    "magma": (0.10, 1.0),    # matplotlib's perceptually uniform maps
    "viridis": (0.00, 1.0),
    "goldfish": (0.0, 1.0),   # the colours of a DAVIS gold-fish frame, perceptually uniform: the water's navy
                              # and blue, the violet of fins on water, the fish's coral and orange
    "canvas": (0.0, 1.0),     # the colours of Fig. 2's RGB canvas maps: its very dark navy,
                              # dark olive, midtone magenta and light cyan
    "canvas_warm": (0.0, 1.0),  # the colours of Fig. 2's RGB canvas maps, its two
    "canvas_cool": (0.0, 1.0),  # branches from their blue: magenta and pink (the sky), sky blue, cyan and green (the road)
}
PAIRED_DARK = [1, 5, 3, 7, 9, 11]   # Paired's dark shades in slot order (blue, red, green, orange, purple, brown); light: i - 1
LIGHT_MIX = 0.55              # a variant's light shade: the model's colour this far towards white (in OKLab: its hue kept)

# Layouts: how the slots get their colours from the colormap (colours.py does the colour science).
#   analogous  the categorical palette (colours.categorical_boxes): one colour per family of models, from the token box
#              colours: CanViT-B the 32 px
#              box colour, aViT the 128 px one made lighter (still the darkest), Learned (STT) the colormap's colour
#              that passes the palette checks with them, farthest from both; CanViT-B's three variants are its colour
#              and two darker (or lighter) versions of it. (colours.categorical, three even places along the
#              colormap, is an earlier rule.)
#   spread     one colour per slot, sampled evenly over CMAPS' stretch and made a series colour (colours.adjust), slot 0
#              darkest: an order, so for ordered things; models are categories, so analogous is the default
LAYOUT = os.environ.get("PAPERSTYLE_LAYOUT", "analogous")
SPREAD = None                 # analogous: the step between the places along the colormap (0.1 to 0.5); None: searched with
                              # the root for the widest grid that passes (colours.categorical)
ROOTS = {}                    # cmap -> CanViT-B's place in [0, 1]; missing: the 32 px box colour's (side_place(32))
FAMILY = {0: "aViT", 1: "CanViT-B", 2: "CanViT-B", 3: "CanViT-B", 4: "Learned"}   # slot -> family

# The colours in use: palette.json; it overrides CMAP and LAYOUT. PAPERSTYLE_PALETTE points at another file;
# PAPERSTYLE_CMAP ignores it.
PALETTE_FILE = Path(os.environ.get("PAPERSTYLE_PALETTE", HERE / "palette.json"))

MODELS = {                    # display name -> (slot, marker); slot 0 is ours; a model keeps its slot in every figure
    "aViT-20k": (0, "o"),                                    # ours
    "BRoPE": (0, "o"),                                        # aViT's encoding of a token's place and size (ours)
    "ours (earlier model)": (0, "o"),
    "CanViT-B, released weights, SA-V": (1, "s"),
    "CanViT-B, DINOv3 backbone, SA-V": (2, "^"),
    "CanViT-B, released": (3, "D"),
    "Learned": (4, "v"),                                      # STT's learned per-slot position embedding
}
ALIASES = {                   # the benchmark's labels and short names -> display name
    "aViT": "aViT-20k",
    "ours": "ours (earlier model)",
    "Rotary": "BRoPE",
    "CanViT-B, released weights, SA-V 20k": "CanViT-B, released weights, SA-V",
    "CanViT-B, DINOv3 backbone, SA-V 20k": "CanViT-B, DINOv3 backbone, SA-V",
    "released CanViT-B": "CanViT-B, released",
}

# ------------------------------------------------------------------------------------------------------------ images
SCENE = 1280                  # scene side, px (avit.fovea.SCENE)
PANEL = 640                   # side of a panel image, px: 1.3 in at 300 DPI needs 390, so 640 keeps detail
ERR_MAX = 1.0                 # error maps: 0 .. 1.0, the loss of predicting the mean
ERR_CMAP = os.environ.get("PAPERSTYLE_ERR_CMAP", "magma")   # error maps
FRAME_LW = 0.5                # panel frame, pt
FIX_SIZE, FIX_LW = 6, 1.0     # fixation cross: size and stroke (LW), pt
FIX_HALO = 0.0                # an outline this wide (pt) on each side of the cross: none (the theme's yellow reads
                              # without it)
BOX_LW, BOX_ALPHA = 0.25, 0.75   # token boxes
# Token boxes coloured by their side (the level of foveation): a light ramp from warm at the fovea to cool at the coarsest
# ring, light enough to show on a photograph (the multi-fovea figure's LEVEL_COLOUR), shared so every figure that colours
# boxes by side uses the same ones. Side in scene px -> colour.
TOKEN_SIDE = {16: "#ffe66d", 32: "#ffb86b", 64: "#ff8fa3", 96: "#c7a6ff", 128: "#8ecbff"}
SIDE_BOX_LW = 0.35            # coloured token boxes: a little heavier than the white ones
SQUARE_LW, SQUARE_ALPHA = 1.0, 0.9   # CanViT's squares (LW)
STAMP_ALPHA = 0.6
MASK = "#f97777"              # predicted object masks, drawn at MASK_ALPHA
MASK_ALPHA = 0.75
DEPTH_CMAP = "mako"           # depth maps (seaborn's mako, as in the paper's horsejump figure; viridis without seaborn)
BLOCK_FILL = "model"          # diagram blocks of a model: its light shade ("model"), grey or white
BLOCK_ROUND = 0.03            # their corner radius, in (0: square)

# ------------------------------------------------------------------------------------------------------------ the style in use
# Fixed, the same in every figure: the CVPR font and the
# paper's text sizes (SIZE), one line width (LW) for every line drawn on the page (axes, ticks, data lines, references,
# arrows, block outlines, the fixation cross, CanViT's squares; only the token boxes and grids inside pictures are finer, as
# a 1 pt line would cover a 16 px box), no frame on pictures, rounded corners on every block and box (ROUND), tick labels
# in the labels' font and size.
LW = 1.0                      # pt
ROUND = 0.03                  # corner radius of blocks and boxes, inches
AXIS = "#808080"              # axis lines and ticks: a mid grey, quieter than the ink of their labels
# Arrows:
# one style for every arrow, in diagrams and on charts, drawn by arrow() or with arrowprops().
ARROW_STYLE = "-|>"           # a filled triangle head on a straight shaft
ARROW_HEAD = 7                # the head's size (matplotlib's mutation scale, pt): 2.8 pt long, 2.8 pt wide
ARROW_COLOUR = "#595959"      # INK_2: quieter than the text, darker than the axes
ARROW_DASH = (0, (3, 2))      # dashed arrows (what is not a step of the model: initial weights, a loss): dashed shaft,
                              # solid head
# Legend swatches: a square with rounded corners, in every legend (use() sets it for any patch,
# bar or area handle) and every key drawn by hand (swatch()).
SWATCH = 0.8                  # side of a swatch, in ems of its label (6.4 pt beside 8 pt text)
SWATCH_ROUND = 1 / 6          # its corner radius, as a fraction of the side
# The choices that remain are tokens: TOKENS lists them. The values in use are style.json ({"tokens": {name: value}});
# PAPERSTYLE_STYLE points at another file. A token missing from the file keeps its default.
STYLE_FILE = Path(os.environ.get("PAPERSTYLE_STYLE", HERE / "style.json"))
FONT_FILES = {"TeX Gyre Termes": "texgyretermes"}            # FONT -> its files' name
SANS = set()
RAMPS = {                     # token boxes by side (TOKEN_SIDE), side in scene px -> colour; "theme" is made from the
                              # colours in use (side_colours), so it follows palette.json
    "theme": None,
    "warm to cool": dict(TOKEN_SIDE),                                                    # 16 px yellow ... 128 px sky blue
    "paper": {16: "#ffb0dd", 32: "#c7a6ff", 64: "#8ecbff", 96: "#ffb86b", 128: "#ffe66d"},   # the paper's (--style ref)
    "white": {s: "#ffffff" for s in TOKEN_SIDE},
}
FIXED = [                     # what is the same in every figure and not a token: (what, value)
    ("Font", "TeX Gyre Termes, the Times of cvpr.sty"),
    ("Text", f"titles {TYPE['title']} pt; axis labels, legends and diagram blocks {TYPE['label']} pt; tick labels, values, "
             f"stamps and notes {TYPE['tick']} pt (never smaller): matplotlib's hierarchy on the CVPR template's sizes, "
             "printed at these sizes since each figure is drawn at its LaTeX width"),
    ("Lines", f"{LW} pt for every line; token boxes and grids inside pictures finer"),
    ("Arrows", f"one style: a straight shaft and a filled head ({ARROW_HEAD} pt), {ARROW_COLOUR}; dashed for what is not "
               "a step of the model"),
    ("Legend swatches", "rounded squares, the side of a capital letter, in every legend and key"),
    ("Fixations", "the theme's yellow cross (its light end, kept for it), no outline"),
    ("References", "the teacher and every threshold: a dashed line in the reference grey, the arrows' dash (ps.reference)"),
    ("Variants of a model", "shades of its hue, darkest for the one the figure is about (ps.shades)"),
    ("Pictures", "no frame"),
    ("Blocks and boxes", "rounded corners"),
    ("Axes", "x and y axes drawn in mid grey with short ticks, tick labels in ink; no background grid; which way is better "
             "an arrow in the value axis's label that points, on the page, along the axis to the better end (up for a y "
             "axis, right for an x axis, when higher is better), however the label is turned"),
    ("Diagram blocks", "no border; rounded corners; the model's fill (style.json)"),
]
TOKENS = [                    # name, group, label, choices, default, what it changes
    ("better", "Charts", "Which way is better", ["y label arrow", "y label", "arrow on the plot", "none"], "y label arrow",
     "y label arrow: an arrow in the value axis's label, 'mIoU \u2191'; y label: '... (higher is "
     "better)'; arrow on the plot: an arrow labelled 'higher is better' in a corner with no data."),
    ("marker_size", "Charts", "Markers (pt)", [3, 4, 5], 4, ""),
    ("reference", "Charts", "DINOv3 reference", ["dashed", "dotted"], "dashed", "DINOv3 is never a series colour."),
    ("stamp", "Images", "Stamps on pictures", ["chip", "halo"], "chip",
     "chip: white text on translucent black, rounded; halo: dark text with a white outline."),
    ("fixation", "Images", "Fixation mark", ["theme cross", "red cross", "black dot", "white cross"], "theme cross",
     "theme cross (from the theme, its yellow reserved for it): a cross in the theme's light end "
     "with a dark outline, also the glimpse-order discs."),
    ("token_ramp", "Images", "Token boxes by side", list(RAMPS), "theme",
     "theme: the light shades of the model colours in use (palette.json), warm at the fovea to cool at the edge; paper: "
     "the paper's multi-fovea figure (16 px light pink ... 128 px yellow)."),
    ("mask", "Images", "Predicted masks", ["theme", "#f97777", "model"], "theme",
     "theme: a colour of the theme's colormap, the farthest from the token boxes; model: aViT's."),
    ("depth_cmap", "Images", "Depth maps", ["theme", "mako", "magma", "viridis"], "theme",
     "theme: the theme's colormap (palette.json's, e.g. thermal), like the token boxes and the masks; "
     "every colormap is re-spaced to equal perceptual steps."),
    ("features", "Images", "Feature maps (3 principal components)", ["OKLab", "RGB"], "OKLab",
     "OKLab: perceptually uniform, the 1st component as lightness, the 2nd and 3rd as colour (a, b); RGB: the three as "
     "red, green and blue, the usual way for DINO's features."),
    ("block_fill", "Diagrams", "Model blocks", ["grey", "role", "palette roles", "model", "white"], "grey",
     "role: a colour code, two tints of the model's palette colour for its parts (the encoder deeper, the canvas update "
     "paler); palette roles: the palette's own light shades, aViT's for the encoder and the palette's most different one "
     "for the canvas update; the teacher grey; model: the model's light shade from the palette, every block."),
]
FRAME_STYLE = "none"
FRAME_LW = 0.0
FIXATION_STYLE = "theme cross"
STAMP_STYLE = "chip"
REFERENCE_LS = "--"
BETTER_ON = True
BETTER_MODE = "y label arrow"
BLOCK_ROUND = ROUND
_RC = {}                      # rcParams set by the style, applied in use()


def style_in_use(path=None):
    """The tokens in use: each token's default, overridden by the style file (STYLE_FILE, or path)."""
    import json
    tokens = {t[0]: t[4] for t in TOKENS}
    p = Path(path or STYLE_FILE)
    if p.exists():
        try:
            tokens.update({k: v for k, v in json.loads(p.read_text()).get("tokens", {}).items() if k in tokens})
        except (ValueError, AttributeError):
            warnings.warn(f"{p} is not a style file ({{\"tokens\": {{...}}}}); using the defaults", stacklevel=2)
    return tokens


def apply_style(tokens):
    """Set the module's constants and the rcParams of use() from the tokens (style_in_use()) and the fixed rules."""
    global FIXATION_STYLE, STAMP_STYLE, TOKEN_SIDE, MASK, DEPTH_CMAP, BLOCK_FILL, REFERENCE_LS, BETTER_ON, BETTER_MODE, _RC
    global FEATURES
    t = tokens
    FIXATION_STYLE, STAMP_STYLE = t["fixation"], t["stamp"]
    TOKEN_SIDE = RAMPS.get(t["token_ramp"]) or "theme"          # "theme": side_colours() makes it from the palette
    MASK, DEPTH_CMAP = t["mask"], t["depth_cmap"]
    BLOCK_FILL = t["block_fill"]
    FEATURES = t["features"]
    REFERENCE_LS = {"dashed": ARROW_DASH, "dotted": ":"}[t["reference"]]
    BETTER_MODE = t["better"] if t["better"] in ("y label", "y label arrow", "arrow on the plot", "none") else "y label arrow"
    BETTER_ON = BETTER_MODE != "none"
    _RC = {"font.size": TYPE["label"], "axes.labelsize": TYPE["label"], "xtick.labelsize": TYPE["tick"],
           "ytick.labelsize": TYPE["tick"], "legend.fontsize": TYPE["legend"], "legend.title_fontsize": TYPE["legend"],
           "axes.titlesize": TYPE["title"], "figure.titlesize": TYPE["title"],
           "axes.edgecolor": AXIS, "xtick.color": AXIS, "ytick.color": AXIS,
           "axes.linewidth": LW, "xtick.major.width": LW, "ytick.major.width": LW, "xtick.minor.width": LW,
           "ytick.minor.width": LW, "lines.linewidth": LW, "grid.linewidth": LW, "hatch.linewidth": LW,
           "axes.grid": False,                                     # no background grid (fixed)
           "lines.markersize": float(t["marker_size"])}


apply_style(style_in_use())

_font_used = None

# The default colour cycle: the model colours (palette()) by slot, the three families first (aViT, CanViT-B, Learned),
# then CanViT-B's two other shades. A series plotted without a colour takes them in this order; a model's series should
# still name its model (ps.line), so its colour does not depend on the order it is plotted in.
CYCLE_SLOTS = (0, 1, 4, 2, 3)


def rc_sections():
    """The rcParams of the style, in sections (comment, {key: value}): everything use() sets but the font's files. The
    stylesheet paperstyle.mplstyle is written from them (write_mplstyle), so plt.style.use() on it and use() agree."""
    from cycler import cycler
    pal = palette()
    return [
        ("Font: TeX Gyre Termes, the Times of cvpr.sty, maths in STIX. Its files are in fonts/: ps.use() finds "
         "them; with plt.style.use() alone, install them first.",
         {"font.family": "serif", "font.serif": [FONT, FALLBACK, "Times New Roman", "Times", "DejaVu Serif"],
          "mathtext.fontset": "stix"}),
        (f"Text sizes, printed at these sizes since every figure is drawn at its LaTeX width (ps.paper_figure): titles "
         f"{TYPE['title']} pt, axis labels and legends {TYPE['label']} pt, tick labels {TYPE['tick']} pt (never smaller).",
         {"font.size": TYPE["label"], "axes.titlesize": TYPE["title"], "figure.titlesize": TYPE["title"],
          "axes.labelsize": TYPE["label"], "legend.fontsize": TYPE["legend"], "legend.title_fontsize": TYPE["legend"],
          "xtick.labelsize": TYPE["tick"], "ytick.labelsize": TYPE["tick"]}),
        ("Ink: text, labels and tick labels in near black.",
         {"text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK, "xtick.labelcolor": INK,
          "ytick.labelcolor": INK}),
        (f"Lines: one width ({LW:g} pt) for every line, axes and ticks included. Markers have a thin ring in the "
         "background colour, which keeps crossing markers apart.",
         {"lines.linewidth": LW, "lines.markersize": _RC["lines.markersize"], "lines.markeredgecolor": SHEET,
          "lines.markeredgewidth": 0.5, "lines.solid_capstyle": "round", "hatch.linewidth": LW,
          "patch.linewidth": 0.5, "patch.edgecolor": SHEET}),
        ("Axes: the x and y axes drawn in mid grey with short ticks, no top or right spine, no background grid. Which way "
         "is better goes in the value axis's label (ps.value_axis).",
         {"axes.facecolor": SHEET, "axes.edgecolor": AXIS, "axes.linewidth": LW, "axes.grid": False,
          "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": True,
          "axes.spines.bottom": True, "axes.titlepad": 3, "axes.labelpad": 1,
          "grid.color": GRID, "grid.linewidth": LW, "grid.linestyle": "-",
          "xtick.bottom": True, "ytick.left": True, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
          "xtick.major.width": LW, "ytick.major.width": LW, "xtick.minor.width": LW, "ytick.minor.width": LW,
          "xtick.color": AXIS, "ytick.color": AXIS, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
          "xtick.minor.visible": False, "ytick.minor.visible": False}),
        ("Colours: a series drawn without a colour takes the model colours (palette.json) in the order "
         f"of slots {', '.join(map(str, CYCLE_SLOTS))}. For a model, use ps.line(model): its colour is its slot's.",
         {"axes.prop_cycle": cycler(color=[pal[s][0] for s in CYCLE_SLOTS if s < len(pal)])}),
        ("Legends: no frame. ps.use() also draws every patch, bar and area handle as a rounded square swatch.",
         {"legend.frameon": False, "legend.handlelength": 1.8, "legend.labelspacing": 0.5, "legend.columnspacing": 1.2,
          "legend.borderaxespad": 0.3}),
        ("Images: no smoothing (maps are cells).",
         {"image.interpolation": "nearest", "image.resample": False}),
        (f"Output: white, PNG at {DPI} DPI, fonts embedded as TrueType in PDFs (no Type 3), tight. ps.save keeps a paper "
         "figure (ps.paper_figure) at exactly its width.",
         {"figure.facecolor": SHEET, "figure.dpi": 150, "savefig.dpi": DPI, "savefig.facecolor": SHEET,
          "savefig.bbox": "tight", "savefig.pad_inches": 0.01, "pdf.fonttype": 42, "ps.fonttype": 42,
          "svg.fonttype": "none"}),
    ]


def rc():
    """The style's rcParams as one dict (rc_sections)."""
    return {k: v for _, d in rc_sections() for k, v in d.items()}


def _rc_value(v):
    """A value as a matplotlib style file writes it: colours without '#' (it starts a comment there)."""
    from cycler import Cycler
    if isinstance(v, Cycler):
        return "cycler('color', [" + ", ".join(f"'{c.lstrip('#')}'" for c in v.by_key()["color"]) + "])"
    if isinstance(v, (list, tuple)):
        return ", ".join(map(str, v))
    if isinstance(v, str) and v.startswith("#"):
        return v[1:]
    return str(v)


def mplstyle_text():
    """paperstyle.mplstyle's text: rc_sections() as a matplotlib style file."""
    import textwrap
    out = ["# The paper's figure style as a matplotlib stylesheet. Written by `python paperstyle.py --mplstyle`",
           "# from paperstyle.py (and style.json, palette.json): edit those, not this file.",
           "#",
           "#     import matplotlib.pyplot as plt",
           "#     plt.style.use(\"paperstyle.mplstyle\")     # the look alone: sizes, lines, axes, colours, output",
           "#",
           "# In a figure script, call ps.use() instead (import paperstyle as ps): it applies the same settings, registers",
           "# the font from fonts/, and draws legend swatches as rounded squares."]
    for comment, d in rc_sections():
        out += [""] + ["# " + line for line in textwrap.wrap(comment, 116)]
        w = max(map(len, d)) + 2
        out += [f"{k + ':':<{w}}{_rc_value(v)}" for k, v in d.items()]
    return "\n".join(out) + "\n"


def write_mplstyle(path=None):
    """Write paperstyle.mplstyle (or path) from the style in use. Returns the path."""
    p = Path(path or STYLE)
    p.write_text(mplstyle_text())
    return p


# ------------------------------------------------------------------------------------------------------------ setup
def _find_font_files():
    """The font's files from the first of FONT_DIRS that has them (fonts/ first, the TrueType files the figures
    embed), so a figure is drawn with the same files wherever it runs."""
    key = FONT_FILES.get(FONT, "texgyretermes")
    for pattern in FONT_DIRS:
        for d in sorted(glob.glob(pattern)):
            files = [f for f in glob.glob(os.path.join(d, "*")) if os.path.basename(f).lower().startswith(key + "-")
                     and "math" not in os.path.basename(f).lower()]
            if files:
                return files
    return []


def use(cmap=None):
    """Apply the style: matplotlib's Agg backend (figures are files), the style's rcParams (rc_sections(), the settings
    of paperstyle.mplstyle), the font and the legend swatches; cmap: the colormap of the model colours, for this run
    (default CMAP). Returns the font's name (FONT, or FALLBACK with a warning)."""
    global _font_used, CMAP
    if cmap:
        CMAP = cmap
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    settings = rc()
    plt.rcParams.update(settings)
    if STYLE.exists() and STYLE.read_text() != mplstyle_text():
        warnings.warn(f"{STYLE.name} differs from the style in paperstyle.py: run `python paperstyle.py "
                      "--mplstyle` to write it again (edit paperstyle.py, not the file)", stacklevel=2)
    names = {f.name for f in font_manager.fontManager.ttflist}
    if FONT not in names:
        for f in _find_font_files():
            font_manager.fontManager.addfont(f)
        names = {f.name for f in font_manager.fontManager.ttflist}
    _font_used = FONT if FONT in names else FALLBACK
    if _font_used != FONT:
        warnings.warn(f"{FONT} not found (looked in fonts/, the system's fonts and TeX Live); drawing in "
                      f"{FALLBACK}. Install {FONT} or put its .otf files in fonts/.", stacklevel=2)
    if FONT in SANS:
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = [_font_used, "Helvetica", "Arial", "DejaVu Sans"]
        plt.rcParams["mathtext.fontset"] = "stixsans"
    else:
        plt.rcParams["font.family"] = "serif"
        plt.rcParams["font.serif"] = [_font_used] + [f for f in settings["font.serif"] if f != _font_used]
    _legend_swatches()
    return _font_used


# ------------------------------------------------------------------------------------------------------------ arrows, swatches
def arrowprops(**kw):
    """The style's arrow for ax.annotate(..., arrowprops=arrowprops())."""
    return dict(arrowstyle=ARROW_STYLE, mutation_scale=ARROW_HEAD, color=ARROW_COLOUR, lw=LW, shrinkA=0, shrinkB=0,
                capstyle="butt", joinstyle="miter", **kw)


def arrow(ax, p0, p1, dashed=False, both=False, transform=None, zorder=4):
    """The style's arrow from p0 to p1 (in transform's coordinates, default the data's). dashed: a dashed shaft (ARROW_DASH)
    with a solid head; both: a head at each end. Returns the patches."""
    from matplotlib.patches import FancyArrowPatch
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    props = dict(mutation_scale=ARROW_HEAD, color=ARROW_COLOUR, lw=LW, transform=transform or ax.transData,
                 zorder=zorder, capstyle="butt", joinstyle="miter")
    if not dashed:
        return [ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="<|-|>" if both else ARROW_STYLE, shrinkA=0, shrinkB=0,
                                             **props))]
    head = 0.4 * ARROW_HEAD                                          # the head's length, pt ("-|>": 0.4 of the scale)
    out = [ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-", shrinkA=head if both else 0, shrinkB=head,
                                        linestyle=ARROW_DASH, **props))]
    for a, b in [(p0, p1)] + ([(p1, p0)] if both else []):          # each head on a shaft too short to see
        out.append(ax.add_patch(FancyArrowPatch(b - (b - a) * 1e-3, b, arrowstyle=ARROW_STYLE, shrinkA=0, shrinkB=0,
                                                **props)))
    return out


def swatch(where, x, y, side, colour, transform=None, zorder=5):
    """A key's swatch: a square of `side` with rounded corners (SWATCH_ROUND), its left middle at (x, y), on an axes or a
    figure (transform: the coordinates of x, y and side, default the axes' data). Returns the patch."""
    from matplotlib.patches import FancyBboxPatch
    p = FancyBboxPatch((x, y - side / 2), side, side, boxstyle=f"round,pad=0,rounding_size={side * SWATCH_ROUND}",
                       fc=colour, ec="none", zorder=zorder, transform=transform or where.transData)
    return where.add_artist(p) if not hasattr(where, "add_patch") else where.add_patch(p)


def _swatch_patch(legend, orig_handle, xdescent, ydescent, width, height, fontsize):
    """A legend's swatch: a rounded square SWATCH ems a side, in the middle of the handle's slot."""
    from matplotlib.patches import FancyBboxPatch
    s = SWATCH * fontsize
    return FancyBboxPatch((-xdescent + (width - s) / 2, -ydescent + (height - s) / 2), s, s,
                          boxstyle=f"round,pad=0,rounding_size={s * SWATCH_ROUND}")


def _legend_swatches():
    """Every legend draws a patch, a bar or a filled area as a rounded square swatch (_swatch_patch), without the white
    outline a bar may have."""
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import to_rgba
    from matplotlib.container import BarContainer
    from matplotlib.legend import Legend
    from matplotlib.legend_handler import HandlerPatch, HandlerPolyCollection, update_from_first_child
    from matplotlib.patches import Patch

    def no_white_edge(p):
        ec = p.get_edgecolor()
        if ec is not None and len(ec) and to_rgba(ec)[3] > 0 and to_rgba(ec)[:3] == (1.0, 1.0, 1.0):
            p.set_edgecolor("none")

    class Swatch(HandlerPatch):
        def update_prop(self, legend_handle, orig_handle, legend):
            super().update_prop(legend_handle, orig_handle, legend)
            no_white_edge(legend_handle)

    class AreaSwatch(HandlerPolyCollection):
        def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
            p = _swatch_patch(legend, orig_handle, xdescent, ydescent, width, height, fontsize)
            self.update_prop(p, orig_handle, legend)
            no_white_edge(p)
            p.set_transform(trans)
            return [p]

    Legend.update_default_handler_map({Patch: Swatch(patch_func=_swatch_patch),
                                       BarContainer: Swatch(patch_func=_swatch_patch, update_func=update_from_first_child),
                                       PolyCollection: AreaSwatch()})


def figure(width="column", height=2.0, rows=1, cols=1, **kw):
    """A figure at its printed size: width "column" (3.25 in), "text" (6.875 in) or inches; height in inches. Returns fig
    and the axes (as plt.subplots)."""
    import matplotlib.pyplot as plt
    w = WIDTHS.get(width, width)
    return plt.subplots(rows, cols, figsize=(w, height), **kw)


# ------------------------------------------------------------------------------------------------------------ models
def name(model):
    """The display name of a model, from a benchmark label or a short name."""
    n = ALIASES.get(model, model)
    if n not in MODELS:
        raise KeyError(f"{model!r} has no colour: add it to paperstyle.MODELS with a slot no other model uses")
    return n


QUALITATIVE = {"Paired"}      # palettes of categories, not orders: perceptual uniformity does not apply


def colormap(cmap=None, uniform=True):
    """A colormap by name: from cmaps/<name>.txt (256 rows of r g b in [0, 1]) or from matplotlib (seaborn's
    mako and rocket when seaborn is there). Every colormap but a qualitative one is made perceptually uniform:
    re-spaced to equal CIEDE2000 steps (colours.respace_uniform), the same colours in the same order.
    uniform=False: as published."""
    return _colormap(cmap or CMAP, uniform)


@functools.lru_cache(maxsize=None)
def _colormap(cmap, uniform):
    import matplotlib
    from matplotlib.colors import ListedColormap
    f = HERE / "cmaps" / f"{cmap}.txt"
    if f.exists():
        cm = ListedColormap(np.loadtxt(f), name=cmap)
    else:
        if cmap not in matplotlib.colormaps:
            try:
                import seaborn  # noqa: F401  registers mako, rocket
            except ImportError:
                pass
        cm = matplotlib.colormaps[cmap]
    if not uniform or cmap in QUALITATIVE:
        return cm
    import colours as cs
    rows = cs._even(cm(np.linspace(0, 1, cm.N))[:, :3], 2048)      # between its own colours, interpolated
    return ListedColormap(cs.respace_uniform(rows), name=cmap)


def _mix(c, t):
    """Towards white (t > 0) or black (t < 0) by |t|."""
    c = np.asarray(c, float)
    return c + (1 - c) * t if t >= 0 else c * (1 + t)


def _samples(cm, cmap, n):
    """n colours from a colormap: Paired's dark shades in slot order, else evenly over CMAPS[cmap] or at its places."""
    if cmap == "Paired":
        return [np.asarray(cm.colors[i]) for i in PAIRED_DARK[:n]]
    spec = CMAPS.get(cmap, (0.1, 0.85))
    if isinstance(spec, list):                     # anchors: n of them, spread over the list (all of them when n fits)
        places = [spec[i] for i in np.linspace(0, len(spec) - 1, n).round().astype(int)] if n <= len(spec) else \
            np.linspace(spec[0], spec[-1], n)
    else:
        places = np.linspace(spec[0], spec[1], n)
    return [np.asarray(cm(t)[:3]) for t in places]


def cmap_rows(cmap=None):
    """A colormap's colours as (n, 3) sRGB: its 256 rows, or a qualitative colormap's own colours (Paired: 12)."""
    cm = colormap(cmap or CMAP)
    if (cmap or CMAP) == "Paired":
        return np.asarray(cm.colors, float)[:, :3]
    return cm(np.linspace(0, 1, 256))[:, :3]


def derive(cmap=None, layout=None, root=None, spread=None, edits=True):
    """The model colours extracted from a colormap, with how they were made: {slots: [(dark, light)], positions, ...}.
    edits: with the colours chosen by hand (palette_edits()), a slot's light shade its colour mixed
    with white; "edited" lists the slots."""
    import copy
    import colours as cs
    out = copy.deepcopy(_derive(cmap or CMAP, layout or LAYOUT, root, spread))
    mine = palette_edits(cmap or CMAP).get("slots", {}) if edits and (layout or LAYOUT) == "analogous" else {}
    for k, hexc in mine.items():
        if int(k) < len(out["slots"]):
            out["slots"][int(k)] = (hexc, cs.tint(hexc, LIGHT_MIX))
    if mine:
        out["categorical"] = [out["slots"][k][0] for k in (0, 3, 4)]          # aViT, CanViT-B (released), Learned
    out["edited"] = sorted(int(k) for k in mine)
    return out


# Colours chosen by hand along the colormap: palette_edits.json, {cmap: {"slots": {slot: hex}, "sides": {side: hex},
# "mask": hex, "cross": hex}}. They take the place of the colours the rules give, for that colormap only; without the file
# every colour is the rule's.
PALETTE_EDITS = Path(os.environ.get("PAPERSTYLE_EDITS", HERE / "palette_edits.json"))


def palette_edits(cmap=None):
    """The hand-picked colours of a colormap ({} when none), or of every colormap with cmap=None."""
    import json
    try:
        every = json.loads(PALETTE_EDITS.read_text()) if PALETTE_EDITS.exists() else {}
    except ValueError:
        every = {}
    every = {k: v for k, v in every.items() if isinstance(v, dict)}
    return every if cmap is None else every.get(cmap, {})


@functools.lru_cache(maxsize=64)
def _derive(cmap, layout, root, spread):
    import colours as cs
    from matplotlib.colors import to_hex
    cmap, layout = cmap or CMAP, layout or LAYOUT
    n = max(slot for slot, _ in MODELS.values()) + 1
    light = lambda h: cs.tint(h, LIGHT_MIX)                                          # noqa: E731
    if layout == "analogous":
        c = cs.categorical_boxes(cmap_rows(cmap), {"aViT": side_place(128), "CanViT-B": side_place(32)},
                                 root=ROOTS.get(cmap) if root is None else root)   # the box colours
        darks = c["slots"][:n]
        out = dict(c, slots=[(d, light(d)) for d in darks])
    elif cmap == "Paired":
        cm = colormap(cmap)
        out = {"slots": [(to_hex(cm.colors[i]), to_hex(cm.colors[i - 1])) for i in PAIRED_DARK[:n]]}
    else:                                                       # even samples over the whole colormap, each made a
        darks = [cs.adjust(to_hex(c))[0] for c in _samples(colormap(cmap), cmap, n)]   # series colour (pale ones darkened)
        out = {"slots": [(d, light(d)) for d in darks], "categorical": darks}
    out.update(cmap=cmap, layout=layout)
    return out


def palette(cmap=None, layout=None, root=None, spread=None):
    """The model colours: one (dark, light) pair of hex colours per slot of MODELS. With no arguments, the colours in use:
    palette.json if it exists, else extracted from CMAP in LAYOUT. Otherwise extracted
    from `cmap` in `layout` (see LAYOUT; root and spread for analogous). A light shade mixes its colour with white."""
    import json
    if cmap is None and layout is None and "PAPERSTYLE_CMAP" not in os.environ and PALETTE_FILE.exists():
        pf = json.loads(PALETTE_FILE.read_text())
        slots = [tuple(pair) for pair in pf["slots"]]
        if pf.get("layout", "analogous") == "analogous":                 # the hand-picked colours of its colormap
            import colours as cs
            for k, hexc in palette_edits(pf.get("cmap")).get("slots", {}).items():
                if int(k) < len(slots):
                    slots[int(k)] = (hexc, cs.tint(hexc, LIGHT_MIX))
        return slots
    return [tuple(p) for p in derive(cmap, layout, root, spread)["slots"]]


def sequential_places(cmap=None, n=7):
    """Where the sequential palette's n colours sit along the colormap, in [0, 1] (CMAPS' stretch)."""
    spec = CMAPS.get(cmap or CMAP, (0.0, 1.0))
    lo, hi = (spec[0], spec[-1]) if isinstance(spec, list) else ((0.0, 1.0) if spec[0] is None else spec)
    return list(np.linspace(lo, hi, n))


def sequential(cmap=None, n=7):
    """n colours at equal perceptual steps along a colormap (CMAPS' stretch), for ordered things."""
    import colours as cs
    places = sequential_places(cmap, n)
    return cs.sequential(cmap_rows(cmap or CMAP), n, places[0], places[-1])


def strip(cmap, n=24):
    """A colormap as n hex stops (for CSS gradients)."""
    from matplotlib.colors import to_hex
    cm = colormap(cmap)
    if cmap == "Paired":
        return [to_hex(c) for c in cm.colors]
    return [to_hex(cm(t)) for t in np.linspace(0, 1, n)]


def colour(model, variant=False):
    """The model's colour, extracted from CMAP: the dark shade of its slot, or the light one for a variant the figure
    names."""
    return palette()[MODELS[name(model)][0]][1 if variant else 0]


NAME_CONTRAST = 4.5           # a model's name written in its colour: at least this contrast on white (WCAG AA for text)


def name_colour(model=None, hex=None):
    """The colour a model's name is written in (a header over its pictures): its colour if that has NAME_CONTRAST on
    white, else the same hue made darker until it has (colours.readable). With thermal's own
    colours STT-B's orange (2.2:1) and CanViT-B + SA-V's pink (2.1:1) are too pale for text; lines, bars and markers keep
    the colour itself."""
    import colours as cs
    return cs.readable(hex or colour(model), NAME_CONTRAST)


SHADE_L = (0.42, 0.76)        # OKLCh lightness of a model's darkest and lightest shade (shades())


SHADE_HUE = 13               # degrees (OKLCh) a family's hue turns per shade (shades(hue=...)): 39 over 4 shades, 13 over 2


def shades(model, n, hue=0.0, L=None):
    """n shades of a model's hue, dark to light: the model's hue and chroma at n lightnesses in equal steps over SHADE_L, so its
    variants (policies, settings) read as one model and their order as the shade. The darkest goes to the variant the
    figure is about (the best, the default). hue: degrees the hue turns at each shade, from the darkest (the model's own
    hue) to the lightest, towards
    the side away from the nearest other family's hue (its own variants, within 25 degrees, do not count), so a family
    spreads apart without reaching another family. L: the (darkest, lightest) OKLCh lightness, SHADE_L by default; a
    wider range for a figure whose shades must be told apart as lines (Figs. 7 and 8: 0.32 to 0.80, 16.6 apart)."""
    import colours as cs
    h = colour(model)
    h0, C = cs.okhue(h), cs.oklch(h)[1]
    sign = 1.0
    if hue:
        turn = lambda a, b: abs((a - b + 180) % 360 - 180)                                   # noqa: E731
        others = [o for o in (cs.okhue(d) for d, _ in palette()) if turn(o, h0) > 25]
        gap = lambda a: min(turn(a, o) for o in others) if others else 0                     # noqa: E731
        end = hue * (n - 1)
        sign = 1.0 if gap(h0 + end) >= gap(h0 - end) else -1.0
    L0, L1 = L or SHADE_L
    ts = np.linspace(0, 1, n) if n > 1 else [0.0]
    return [cs.oklch_hex(L0 + (L1 - L0) * t, C, h0 + sign * hue * (n - 1) * t) for t in ts]


def marker(model):
    return MODELS[name(model)][1]


OURS_LW = 1.5                 # aViT (slot 0), the paper's subject: a slightly heavier line, drawn on top


def line(model, variant=False, label=None):
    """Keyword arguments for ax.plot: the model's colour and marker, its display name as the label; ours (slot 0) a
    slightly heavier line on top of the others."""
    ours = MODELS[name(model)][0] == 0
    return {"color": colour(model, variant), "marker": marker(model), "label": label or name(model),
            "zorder": 3 if ours else 2, **({"lw": OURS_LW} if ours else {})}


def label_reference(ax, y, text, x=None, below=False):
    """Name a reference line at its left end (where the curves usually start far from it), just above it (or below)."""
    x0, _ = ax.get_xlim()
    ax.annotate(text, (x0 if x is None else x, y), xytext=(2, -1.5 if below else 1.5), textcoords="offset points",
                ha="left", va="top" if below else "bottom", fontsize=SIZE["small"], color=INK_2)


def value_axis(ax, metric, better="higher", axis="y"):
    """Mark the panel's value axis: its metric ("mIoU") and which way is better. Returns the metric (for a title). ps.save
    then says which way is better as the style sets it (BETTER_MODE): in the y axis label, "mIoU (higher is better)"
    (the panel's own y label if it has one, else the metric; panels whose y tick labels are hidden, sharing the axis of
    their neighbour, get none), or "mIoU ↑", or an arrow on the plot in a corner where it covers nothing."""
    ax._ps_better = better
    ax._ps_metric = metric
    ax._ps_value_axis = axis                                    # "y", or "x" for a chart whose values run across
    return metric


def _better_label(ax, d):
    """The value axis's label with which way is better (BETTER_MODE "y label" or "y label arrow"; the value axis is y, or
    x when value_axis said so), on two lines when one is too long for the axes (measured once the layout is final)."""
    xa = getattr(ax, "_ps_value_axis", "y") == "x"
    get, put = (ax.get_xlabel, ax.set_xlabel) if xa else (ax.get_ylabel, ax.set_ylabel)
    shown = (ax.xaxis.get_tick_params(which="major").get("labelbottom", True) if xa else
             ax.yaxis.get_tick_params(which="major").get("labelleft", True))
    if not shown and not get():
        return                                                  # a panel sharing its neighbour's value axis
    siblings = (ax.get_shared_x_axes() if xa else ax.get_shared_y_axes()).get_siblings(ax)
    shared = {getattr(a, "_ps_metric", None) for a in siblings} - {None}
    base = get() or ("Score" if len(shared) > 1 else getattr(ax, "_ps_metric", "") or "")   # one axis, several metrics
    if "better" in base or any(a in base for a in ("↑", "↓", "←", "→", "uparrow", "downarrow", "rightarrow", "leftarrow")):
        return
    if BETTER_MODE == "y label arrow":                          # the arrow in mathtext (STIX), which every font has
        arrow = better_arrow(ax, d, xa)
        # at the end of the label it points to, so it points away from the words (on Fig. 9's
        # "Runtime (ms) <-", whose arrow pointed back at its own label): "<- Runtime (ms)", "Score ->"
        put((f"{arrow} {base}" if _glyph(ax, d, xa) == "left" else f"{base} {arrow}").strip())
        return
    words = f"({d} is better)"
    put(f"{base} {words}".strip())
    from matplotlib.figure import Figure
    root = ax.figure
    while not isinstance(root, Figure):                        # a panel of a sub-figure: its root figure lays it out
        root = root.figure
    root.draw_without_rendering()                              # the layout as it will be saved, then measure
    lab = (ax.xaxis if xa else ax.yaxis).label
    room = ax.get_window_extent().width if xa else ax.get_window_extent().height
    size = lab.get_window_extent().width if xa else lab.get_window_extent().height
    if base and size > 0.98 * room:
        put(f"{base}\n{words}")


def _glyph(ax, d, xa=False):
    """The way the better arrow points in its label's own text (right, up, left, down); see better_arrow."""
    up = (d == "higher") != (ax.xaxis_inverted() if xa else ax.yaxis_inverted())   # the better end is up (y) or right (x)
    page = ("right" if up else "left") if xa else ("up" if up else "down")
    ways = ["right", "up", "left", "down"]                      # anticlockwise: text turned by 90 degrees turns its arrow
    turn = round(((ax.xaxis if xa else ax.yaxis).label.get_rotation() % 360) / 90)
    return ways[(ways.index(page) - turn) % 4]


def better_arrow(ax, d, xa=False):
    """The arrow of an axis label saying which way is better, by one convention: on the page, the
    arrow points along its axis to the better end. Higher is better: up beside a y axis, right under an x axis (left or
    down when lower is better, or when the axis is inverted), whichever way the label is turned. So a y label turned on
    its side (90 degrees) carries a right arrow in its text, which reads as pointing up. The label puts the arrow at the
    end it points to (_better_label): after the words when it points right or up, before them when it points left or
    down, so it never points back at its own words."""
    return {"right": r"$\rightarrow$", "up": r"$\uparrow$", "left": r"$\leftarrow$",
            "down": r"$\downarrow$"}[_glyph(ax, d, xa)]


BETTER_SIZE = TYPE["annotation"]             # points: the arrow's label
BETTER_LEN = 0.2              # the arrow's length, as a fraction of the axes' height
CORNERS = ("upper left", "upper right", "lower right", "lower left")


def better(ax, direction="higher", where="auto", text=None):
    """An arrow on the plot pointing the better way (up for "higher", down for "lower"), labelled "higher is better" or
    "lower is better", by an inside edge of the axes. where: a corner ("upper left", ...) or "auto", the first corner of
    CORNERS where the arrow and its label cover no line, marker, bar, text or legend of the axes (else the corner covering
    the least). Draw it after the data and the limits (ps.save does it for value_axis)."""
    from matplotlib.path import Path as MPath
    from matplotlib.transforms import Bbox
    fig = ax.figure
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    px = fig.dpi / 72                                                    # display px per point
    mine = getattr(ax, "_ps_better_artists", [])
    paths, boxes = [], []
    for ln in ax.lines:
        if ln in mine or not ln.get_visible():
            continue
        xy = ln.get_transform().transform(np.asarray(ln.get_xydata(), float))
        xy = xy[np.isfinite(xy).all(1)]
        pad = (ln.get_markersize() / 2 if ln.get_marker() not in (None, "", "None", " ") else 0) + ln.get_linewidth() / 2 + 1.5
        if len(xy) > 1 and ln.get_linestyle() not in ("None", "", " "):
            paths.append((MPath(xy), pad * px))
        if ln.get_marker() not in (None, "", "None", " "):
            boxes += [Bbox.from_extents(x - pad * px, y - pad * px, x + pad * px, y + pad * px) for x, y in xy]
    for a in list(ax.patches) + list(ax.texts) + list(ax.collections) + ([ax.get_legend()] if ax.get_legend() else []):
        if a in mine or not a.get_visible():
            continue
        try:
            boxes.append(a.get_window_extent(r).padded(1.5 * px))
        except Exception:                                                # noqa: BLE001  (an artist without an extent)
            pass
    up = direction == "higher"
    best = None
    for corner in (CORNERS if where == "auto" else (where,)):
        v, h = corner.split()
        x = 0.03 if h == "left" else 0.97
        lo, hi = (0.94 - BETTER_LEN, 0.94) if v == "upper" else (0.06, 0.06 + BETTER_LEN)
        arrow = ax.annotate("", xy=(x, hi if up else lo), xytext=(x, lo if up else hi), xycoords="axes fraction",
                            arrowprops=arrowprops())
        label = ax.text(x + (0.022 if h == "left" else -0.022), (lo + hi) / 2, text or f"{direction} is better",
                        transform=ax.transAxes, fontsize=BETTER_SIZE, color=AXIS, va="center",
                        ha="left" if h == "left" else "right")
        a0, a1 = ax.transAxes.transform([(x, lo), (x, hi)])
        area = Bbox.union([label.get_window_extent(r), Bbox.from_extents(a0[0] - 3 * px, a0[1], a1[0] + 3 * px, a1[1])]).padded(1 * px)
        hits = sum(b.overlaps(area) for b in boxes) + sum(
            pth.intersects_bbox(area.padded(pad), filled=False) for pth, pad in paths)
        if best is None or hits < best[0]:
            if best:
                best[1].remove(); best[2].remove()
            best = (hits, arrow, label)
        else:
            arrow.remove(); label.remove()
        if hits == 0:
            break
    ax._ps_better_artists = mine + [best[1], best[2]]
    return best[1], best[2]


def place_better(fig):
    """Say which way is better on every panel value_axis marked (each once), as the style sets it: in the y label, or an
    arrow on the plot; nothing when the style turns it off."""
    if not BETTER_ON:
        return
    for ax in fig.axes:
        d = getattr(ax, "_ps_better", None)
        if not d or getattr(ax, "_ps_better_done", False):
            continue
        ax._ps_better_done = True
        if BETTER_MODE == "arrow on the plot":
            if not getattr(ax, "_ps_better_artists", None):
                better(ax, d)
        else:
            _better_label(ax, d)


def legend(where, models, variant=False, kind="line", reference=None, **kw):
    """A legend for `models` on an axes or a figure: lines with markers (kind="line") or squares (kind="bar"). Each entry
    is a model (name or a benchmark label), or (label, model, variant) for a label of the figure's own in a model's shade.
    reference: a label for the dashed DINOv3 line, or ("star", label) for its point."""
    import matplotlib.pyplot as plt
    handles, labels = [], []
    for m in models:
        label, m, var = m if isinstance(m, tuple) else (name(m), m, variant)
        if kind == "bar":
            handles.append(plt.Rectangle((0, 0), 1, 1, color=colour(m, var)))      # drawn as a rounded swatch (use())
        else:
            handles.append(plt.Line2D([], [], color=colour(m, var), marker=marker(m)))
        labels.append(label)
    if reference:
        star = isinstance(reference, tuple)
        handles.append(plt.Line2D([], [], color=REFERENCE, ls="" if star else REFERENCE_LS, marker="*" if star else None,
                                  markersize=8 if star else None, mec=REFERENCE, mew=0.3, lw=LW))
        labels.append(reference[1] if star else reference)
    if kind == "bar" and not reference:
        kw.setdefault("handlelength", SWATCH)                  # the swatch fills its slot: no gap before the label
    return where.legend(handles, labels, **kw)


def reference(ax, value, label=None, axis="y"):
    """A reference across the axes: the teacher's score (DINOv3) or any threshold (100 % of the teacher, a target), one
    style in every figure: REFERENCE grey, REFERENCE_LS (the arrows' dash, ARROW_DASH), LW, under the data. axis "y": a horizontal
    line at y = value; "x": a vertical line at x = value."""
    line = ax.axhline if axis == "y" else ax.axvline
    return line(value, color=REFERENCE, ls=REFERENCE_LS, lw=LW, label=label, zorder=1)


def reference_point(ax, x, y, label=None):
    """DINOv3 at one point (e.g. its compute and score): a star."""
    return ax.plot([x], [y], ls="", marker="*", markersize=8, color=REFERENCE, mec=REFERENCE, mew=0.3, label=label, zorder=4)


def bars(ax, groups, series, width=0.82, values=None):
    """Grouped bars. groups: the tick labels; series: [(label, values, colour)], one bar per group each, side by side,
    filling `width` of each group; colour is one colour or one per group. values: a format such as "{:.0f}" to print each
    bar's value above it. No vertical grid. Returns the bar containers."""
    n = len(series)
    w = width / n
    out = []
    for j, (label, vals, col) in enumerate(series):
        x = np.arange(len(groups)) + (j - (n - 1) / 2) * w
        out.append(ax.bar(x, vals, width=w, color=col, label=label))
        if values:
            for xi, v in zip(x, vals):
                ax.annotate(values.format(v), (xi, v), xytext=(0, 1), textcoords="offset points", ha="center",
                            va="bottom", fontsize=SIZE["small"])
    if values:                                     # room above the tallest bar for its value (a set ylim overrides it)
        top = max(max(vals) for _, vals, _ in series)
        ax.set_ylim(0, top * 1.1)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups)
    ax.grid(axis="x", visible=False)
    return out


def shade_legend(where, dark, light, **kw):
    """A legend for a figure whose colours are its models and whose shades mean something: a dark and a light grey swatch
    labelled with what the dark shade (the model) and the light shade (its variant) stand for."""
    import matplotlib.pyplot as plt
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in SHADES]
    kw.setdefault("handlelength", SWATCH)
    return where.legend(handles, [dark, light], **kw)


def glimpse_axis(ax, counts=(1, 2, 4, 8, 16), label="Glimpses per frame"):
    """Glimpse counts on a log-2 axis, labelled 1, 2, 4, ..."""
    ax.set_xscale("log", base=2)
    ax.set_xticks(list(counts))
    ax.set_xticklabels([str(c) for c in counts])
    ax.minorticks_off()
    if label:
        ax.set_xlabel(label)


# ------------------------------------------------------------------------------------------------------------ images
def panel(ax, side=PANEL, scene=SCENE):
    """An axes for a side x side image: no ticks, no grid, the style's frame (FRAME_STYLE: none, thin grey or dark), the
    limits fixed so a mark at the scene's edge does not grow it. scene: the side in px of the scene the marks are given in
    (1280 for the earlier model, 720 for the paper's aViT models)."""
    ax._ps_scene = scene
    ax.set_xticks([]); ax.set_yticks([])
    ax.grid(False)
    ax.set_xlim(-0.5, side - 0.5); ax.set_ylim(side - 0.5, -0.5)
    for s in ax.spines.values():
        s.set_visible(False)                                         # pictures have no frame (fixed)


def _scale(ax):
    """Panel px per scene px, from the panel's limits and scene side (set by panel())."""
    return (ax.get_xlim()[1] + 0.5) / getattr(ax, "_ps_scene", SCENE)


def fixation(ax, x, y):
    """A fixation (x, y), in scene px, in the style's mark (FIXATION_STYLE): a red cross, a black dot in a white ring, or
    a white cross."""
    s = _scale(ax)
    if FIXATION_STYLE == "black dot":
        ax.plot([x * s], [y * s], "o", color="black", mec="white", ms=FIX_SIZE * 0.55, mew=FIX_LW * 0.7, zorder=5)
    else:
        import matplotlib.patheffects as pe
        c = "white" if FIXATION_STYLE == "white cross" else fixation_colour()
        halo = [pe.withStroke(linewidth=FIX_LW + 2 * FIX_HALO, foreground=INK if _light(c) else "white")] \
            if FIX_HALO > 0 else []    # an outline in the opposite lightness, when FIX_HALO asks for one
        ax.plot([x * s], [y * s], "+", color=c, mec=c, ms=FIX_SIZE, mew=FIX_LW, zorder=5,   # mec: the style's white
                path_effects=halo)                                                         # ring is for chart markers


def order(ax, x, y, k):
    """The glimpse's number k in a red disc with a white ring, at (x, y) in scene px."""
    s = _scale(ax)
    ax.text(x * s, y * s, str(k), color=INK if _light(fixation_colour()) else "white", fontsize=SIZE["small"] - 1,
            fontweight="bold", ha="center",
            va="center", zorder=6, clip_on=True,
            bbox=dict(boxstyle="circle,pad=0.15", fc=fixation_colour(), ec=INK if _light(fixation_colour()) else "white",
                      lw=0.6))


def token_boxes(ax, boxes, by_side=False):
    """Outlines of token boxes; boxes: (x0, y0, side) in scene px. Thin white, or (by_side) each in the colour of its side
    (TOKEN_SIDE: warm at the fovea, cool at the coarsest ring), coarse boxes first so the fine ones are on top."""
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Rectangle
    s = _scale(ax)
    boxes = sorted((tuple(b) for b in boxes), key=lambda b: -b[2]) if by_side else list(boxes)
    rects = [Rectangle((x0 * s - 0.5, y0 * s - 0.5), side * s, side * s) for x0, y0, side in boxes]
    ramp = side_colours() if by_side else None
    colours = [ramp.get(int(round(side)), "white") for _, _, side in boxes] if by_side else "white"
    ax.add_collection(PatchCollection(rects, facecolor="none", edgecolor=colours, lw=SIDE_BOX_LW if by_side else BOX_LW,
                                      alpha=1.0 if by_side else BOX_ALPHA, zorder=3))


def square(ax, cx, cy, side):
    """A CanViT viewpoint: a white square of side `side` centred at (cx, cy), all in scene px."""
    from matplotlib.patches import Rectangle
    s = _scale(ax)
    ax.add_patch(Rectangle(((cx - side / 2) * s - 0.5, (cy - side / 2) * s - 0.5), side * s, side * s, fill=False,
                           lw=SQUARE_LW, ec="white", alpha=SQUARE_ALPHA))


def stamp(ax, text):
    """A small label at the panel's bottom left: white on translucent black (STAMP_STYLE "chip"), or dark text with a white
    outline ("halo")."""
    side = ax.get_xlim()[1] + 0.5
    if STAMP_STYLE == "halo":
        import matplotlib.patheffects as pe
        ax.text(side * 0.03, side * 0.97, text, color=INK, fontsize=SIZE["small"], va="bottom", ha="left", zorder=7,
                path_effects=[pe.withStroke(linewidth=1.6, foreground="white")])
        return
    ax.text(side * 0.03, side * 0.97, text, color="white", fontsize=SIZE["small"], va="bottom", ha="left", zorder=7,
            bbox=dict(boxstyle="round,pad=0.2,rounding_size=0.15", fc="black", ec="none", alpha=STAMP_ALPHA))


def theme_cmap():
    """The colormap of the colour theme in use (palette.json's, else CMAP), or None for a qualitative one."""
    import json
    try:
        name = json.loads(PALETTE_FILE.read_text()).get("cmap") if PALETTE_FILE.exists() else CMAP
    except ValueError:
        name = CMAP
    return name if name in CMAPS else (CMAP if CMAP in CMAPS else None)


def side_place(side):
    """Where a token box side's colour sits along the theme's colormap (side_colours with "theme": SIDE_PLACES, the 128 px
    boxes at its dark end, the 16 px at its light end)."""
    sides = sorted(RAMPS["warm to cool"])
    k = len(sides) - 1 - sides.index(side)
    return SIDE_PLACES[0] + (SIDE_PLACES[1] - SIDE_PLACES[0]) * k / (len(sides) - 1)


def side_colours(cm=None, edits=True):
    """Token box colour by side (px -> colour): the style's ramp, or with "theme" the colours of the theme's colormap
   : five equal perceptual steps along it
    (SIDE_PLACES of the perceptually uniform map), the 16 px boxes at the fovea its hot, light end, the 128 px boxes at
    the edge its cool end. A qualitative theme gives the light shades of the model colours, by hue."""
    if TOKEN_SIDE != "theme" and cm is None:
        return TOKEN_SIDE
    sides = sorted(RAMPS["warm to cool"])
    cm = cm or theme_cmap()
    if cm:
        import colours as cs
        steps = cs.sequential(cmap_rows(cm), len(sides), *SIDE_PLACES)      # dark to light
        out = dict(zip(sides, steps[::-1]))
        if edits:                                                           # hand-picked (palette_edits.json)
            out.update({int(k): v for k, v in palette_edits(cm).get("sides", {}).items() if int(k) in out})
        return out
    import colorsys
    from matplotlib.colors import to_rgb
    lights = [light for _, light in palette()]
    warm = lambda c: (40 - colorsys.rgb_to_hls(*to_rgb(c))[0] * 360) % 360          # noqa: E731
    return {s: c for s, c in zip(sides, sorted(lights, key=warm))}


SIDE_PLACES = (0.12, 0.76)    # the stretch of the theme's colormap the token box colours are taken from (kept
                              # below the light end, so that yellow is the fixation cross's alone) (its darkest and
                              # palest ends are left out: dark or near-white lines vanish on a photograph)


def mask_colour(cm=None):
    """The colour of predicted masks: MASK, aViT's colour ("model"), or ("theme") a colour of the theme's colormap at the
    lightness of a mask (MASK_L) that stands out on photographs (the blue it was is "the same as the
    sky"; "a colour in the style sheet palette"): of the colormap's hues, those at least MASK_FROM_MARKS from every token
    box colour, the fixation cross and every model colour (mask_marks: the colours the figures with masks show), and of
    those the one that the colours of the pictures the paper draws masks on (SCENE_COLOURS) resemble least: each picture
    colour counts exp(-(d / MASK_LIKE)^2) at OKLab distance d, so near colours count most and none is cut off at a
    threshold. For thermal: violet, #8c87fa. (Darker versions give an olive, thermal's yellow made darker, which
    does not fit the palette.)"""
    if cm is None and MASK == "model":
        return colour("aViT-20k")
    if cm is None and MASK != "theme":
        return MASK
    cm = cm or theme_cmap()
    if not cm:
        return "#f97777"
    return palette_edits(cm).get("mask") or _theme_mask(cm)                    # hand-picked (palette_edits.json) first


def mask_marks(cm):
    """The colours a theme's mask must not resemble: the token box colours, the fixation cross, and the model colours of
    the palette in use when it is this colormap's, else of the palette the colormap gives. The models' own colours only:
    their light shades are not drawn in the figures with masks (Figs. 3 and 6)."""
    import json
    try:
        in_use = json.loads(PALETTE_FILE.read_text()).get("cmap") if PALETTE_FILE.exists() else None
    except ValueError:
        in_use = None
    models = palette() if in_use == cm else derive(cm, "analogous")["slots"]
    return list(side_colours(cm).values()) + [fixation_colour()] + [dark for dark, _ in models]


@functools.lru_cache(maxsize=None)
def _theme_mask(cm):
    import colours as cs
    marks = mask_marks(cm)
    cand = [cs.oklch_hex(MASK_L, max(cs.oklch(h)[1], 0.12), cs.okhue(h))          # every hue of the colormap, at a
            for h in (cs.rgb2hex(r) for r in cmap_rows(cm)[::4])]                # mask's lightness
    apart = lambda c: min(cs.de_ok(c, m) for m in marks)                          # noqa: E731
    kept = [c for c in cand if apart(c) >= MASK_FROM_MARKS]
    if not kept:
        return max(cand, key=apart)
    try:
        scene = np.load(SCENE_COLOURS).astype(float)
    except OSError:
        return max(kept, key=apart)                                               # without the sample: far from the marks
    like = lambda c: np.exp(-(np.linalg.norm(scene - cs.oklab_lin(cs.lin(cs.hex2rgb(c))), axis=1) / MASK_LIKE) ** 2).mean()  # noqa: E731
    return min(kept, key=like)


# 4,000 colours (OKLab, shuffled: no picture) of the pictures the paper draws masks on: the three NYUv2 frames of Fig. 5
# and frames 14, 20 and 35 of DAVIS horsejump-high (Fig. 2), 64 x 64 px each.
SCENE_COLOURS = HERE / "cmaps" / "scene_colours.npy"
MASK_LIKE = 0.10              # OKLab: the scale of resemblance (a picture colour this far counts 1/e); 0.06 to 0.12 all
                              # pick a violet for thermal, 0.08 an olive by 4 %
MASK_FROM_MARKS = 0.15 * 100  # OKLab x 100: a mask's colour at least this far from every token box, cross and model colour
MASK_L = 0.68                 # OKLCh lightness of a theme mask colour: light enough to read as a fill on a photograph


# The width each figure of the paper is placed at, from its \includegraphics (the keys are the figures' LaTeX labels).
PLACED = {"fig:teaser": 6.875, "fig:method": 6.875, "fig:video_avit": 6.875, "fig:zoom_rope": 3.25,
          "fig:pentagon_pair": 3.25, "fig:multi-fovea-qual": 6.875, "fig:multiple_foveation": 3.25,
          "fig:information_gain": 2.275, "fig:breakdown": 3.25}


def paper_width(label):
    r"""The width in inches LaTeX places the paper's figure `label` at (PLACED, from the paper's \includegraphics)."""
    if label not in PLACED:
        raise KeyError(f"{label}: not a figure of the paper (PLACED)")
    return PLACED[label]


def paper_figure(label, height, rows=1, cols=1, width=None, **kw):
    r"""A figure for the paper's figure `label`, drawn at the width LaTeX places it at (paper_width), so LaTeX scales it
    by 1 and the text prints at SIZE (the paper's caption size). Returns fig and axes, as plt.subplots; include the PDF
    with \includegraphics[width=...] equal to that width (e.g. \linewidth), never another."""
    import matplotlib.pyplot as plt
    kw.setdefault("layout", "constrained")                      # inside the page width: save() does not crop it
    fig, ax = plt.subplots(rows, cols, figsize=(width or paper_width(label), height), **kw)   # width: another LaTeX width, said where it is included
    fig._ps_label = label
    return fig, ax


def for_paper(fig, label):
    """Mark a figure made another way (plt.figure, subfigures) as the paper's figure `label`: it must be
    paper_width(label) wide, and save() writes it at exactly its size (no cropping)."""
    w = fig.get_size_inches()[0]
    if abs(w - paper_width(label)) > 0.005:
        raise ValueError(f"{label} is placed {paper_width(label)} in wide; this figure is {w:.3f} in")
    fig._ps_label = label
    return fig


FIX_PLACE = 0.97              # the fixation cross's place on the theme's colormap: its yellow, kept for the cross alone (the
                              # token boxes stop at SIDE_PLACES[1])


def fixation_colour(cm=None, edits=True):
    """The colour of fixation marks: the theme's yellow (FIXATION_STYLE "theme cross": the colormap at FIX_PLACE, or the
    colour hand-picked for it in palette_edits.json), else FIXATION red. cm: that colormap's instead of the theme's."""
    if FIXATION_STYLE == "red cross" and cm is None:
        return FIXATION
    import colours as cs
    cm = cm or theme_cmap()
    if not cm:
        return colour("aViT-20k")
    if edits and palette_edits(cm).get("cross"):
        return palette_edits(cm)["cross"]
    rows = cmap_rows(cm)
    return cs.rgb2hex(rows[int(round(FIX_PLACE * (len(rows) - 1)))])


def _light(c):
    """Whether a colour is light (OKLab lightness over 0.7): a dark outline and dark text go with it."""
    import colours as cs
    return cs.oklch(c)[0] > 0.7


def mask(ax, m, colour=None):
    """A predicted object mask (H, W) of 0/1 over the panel's picture, in MASK (or aViT's colour when the style says
    "model"), at MASK_ALPHA."""
    from matplotlib.colors import to_rgba
    c = colour or mask_colour()
    rgba = np.zeros(np.shape(m) + (4,))
    rgba[np.asarray(m) > 0.5] = to_rgba(c, MASK_ALPHA)
    return ax.imshow(rgba, zorder=2)


def depth_cmap():
    """The colormap of depth maps (DEPTH_CMAP), perceptually uniform (colormap()); mako comes with seaborn, so without it
    viridis."""
    try:
        return colormap(theme_cmap() or "viridis") if DEPTH_CMAP == "theme" else colormap(DEPTH_CMAP)
    except (KeyError, ValueError):
        return colormap("viridis")


def depth_map(ax, d, near_light=True):
    """A depth map (H, W), near light and far dark (near_light), in the style's colormap. Returns the image."""
    d = np.asarray(d, float)
    lo, hi = np.percentile(d, 2), np.percentile(d, 98)
    v = np.clip((d - lo) / max(hi - lo, 1e-9), 0, 1)
    return ax.imshow(1 - v if near_light else v, cmap=depth_cmap(), vmin=0, vmax=1)


FEATURES = "OKLab"
FEATURE_L = (0.32, 0.92)      # OKLab lightness of the 1st component's lowest and highest values
FEATURE_AB = 0.16             # OKLab a and b at the 2nd and 3rd components' ends (chroma lowered where sRGB needs it)


def feature_rgb(pc):
    """A feature map's first three principal components (..., 3) in [0, 1] (each between its 1st and 99th
    percentile) -> sRGB (..., 3) in [0, 1], as the style sets it (FEATURES): "RGB", the three as red,
    green and blue; "OKLab", perceptually uniform: the 1st as lightness, the 2nd and 3rd as the a and b axes, each
    cell's chroma lowered (hue and lightness kept) until it is in sRGB."""
    pc = np.asarray(pc, float)
    if FEATURES == "RGB":
        return np.clip(pc, 0, 1)
    L = FEATURE_L[0] + (FEATURE_L[1] - FEATURE_L[0]) * pc[..., 0]
    a, b = (pc[..., 1] - 0.5) * 2 * FEATURE_AB, (pc[..., 2] - 0.5) * 2 * FEATURE_AB
    M2 = np.array([[1, 0.3963377774, 0.2158037573], [1, -0.1055613458, -0.0638541728], [1, -0.0894841775, -1.2914855480]])
    M1 = np.array([[4.0767416621, -3.3077115913, 0.2309699292], [-1.2684380046, 2.6097574011, -0.3413193965],
                   [-0.0041960863, -0.7034186147, 1.7076147010]])
    def to_lin(k):                                              # OKLab with chroma times k -> linear sRGB
        lab = np.stack([L, a * k, b * k], -1)
        return ((lab @ M2.T) ** 3) @ M1.T
    lo, hi = np.zeros(L.shape), np.ones(L.shape)               # the largest chroma factor in [0, 1] that fits, per cell
    for _ in range(18):
        mid = (lo + hi) / 2
        r = to_lin(mid)
        ok = np.all((r >= -1e-4) & (r <= 1 + 1e-4), -1)
        lo, hi = np.where(ok, mid, lo), np.where(ok, hi, mid)
    r = np.clip(to_lin(lo), 0, 1)
    return np.where(r <= 0.0031308, 12.92 * r, 1.055 * r ** (1 / 2.4) - 0.055)


GREY_BLOCK = "#e6e6e6"        # a grey block: the teacher always, every block with BLOCK_FILL "grey"
ROLE_L = {"encoder": 0.86, "canvas": 0.935}   # BLOCK_FILL "role": OKLCh lightness of each part's tint
ROLE_C = 0.05                 # its chroma (lowered where sRGB needs it): pale enough for 8 pt ink on it
ROLE_PLACES = ROLE_L          # the parts a block can be (role_fill)


def role_fill(role, model="aViT-20k"):
    """The tint of a part of a model in a diagram (ROLE_L: "encoder", "canvas"): the model's colour in the palette
    (palette.json), its hue at the
    part's lightness, so the parts of one model read as one colour in two depths: the encoder deeper, the canvas update
    paler."""
    import colours as cs
    return cs.oklch_hex(ROLE_L[role], ROLE_C, cs.okhue(colour(model)))


ROLE_SLOT = {"encoder": 0, "canvas": None}   # BLOCK_FILL "palette roles": the palette slot whose light shade each part
                                             # takes; None: the slot whose light shade is farthest from the encoder's


def palette_role_fill(role):
    """A part's fill taken as it is from palette.json: the light shade of the slot ROLE_SLOT names, the canvas update the slot farthest (OKLab) from the
    encoder's."""
    import colours as cs
    lights = [light for _, light in palette()]
    enc = lights[ROLE_SLOT["encoder"]]
    if role == "encoder":
        return enc
    slot = ROLE_SLOT["canvas"]
    return lights[slot] if slot is not None else max(lights, key=lambda c: cs.de_ok(c, enc))


def block_fill(model="aViT-20k", role=None):
    """The fill of a diagram block that stands for a model (role: the part of it, "encoder" or "canvas"): grey, white,
    the part's tint ("role"; grey for a block with no part) or the model's light shade ("model") (BLOCK_FILL)."""
    if BLOCK_FILL == "role":
        return role_fill(role) if role in ROLE_PLACES else GREY_BLOCK
    if BLOCK_FILL == "palette roles":
        return palette_role_fill(role) if role in ROLE_PLACES else GREY_BLOCK
    return {"grey": GREY_BLOCK, "white": "#ffffff"}.get(BLOCK_FILL) or colour(model, variant=True)


def big(a, side=PANEL):
    """(G, G) or (G, G, 3) cells -> (side, side[, 3]), each cell a square block (side a multiple of G)."""
    a = np.asarray(a)
    r = side // a.shape[0]
    return np.kron(a, np.ones((r, r) + (1,) * (a.ndim - 2), dtype=a.dtype))


def error_map(ax, err, side=PANEL):
    """Per-cell error (G, G), standardised: magma, 0 .. ERR_MAX. Returns the image, for colourbar()."""
    return ax.imshow(big(err, side), cmap=colormap(ERR_CMAP), vmin=0, vmax=ERR_MAX)


def colourbar(fig, im, ax, label="squared error per cell (standardised)", ticks=(0, 0.25, 0.5, 0.75, 1.0)):
    """A thin horizontal colourbar under `ax` (one axes, or a column of them: under the last), in an inset so the grid
    of panels keeps its size. Values above the scale's top show as an arrow."""
    bottom = np.atleast_1d(ax).ravel()[-1]
    cax = bottom.inset_axes([0.05, -0.09, 0.9, 0.045])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="max", label=label, ticks=list(ticks))
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=SIZE["small"], pad=1)
    cb.ax.xaxis.label.set_size(SIZE["small"])
    return cb


# ------------------------------------------------------------------------------------------------------------ output
def save(fig, where, name=None):
    """Write the figure as PDF and PNG (DPI) and close it. where: the script's __file__ (the files go next to it, named
    after it), a folder (with name), or a path without suffix. Returns the two paths."""
    import matplotlib.pyplot as plt
    p = Path(where)
    if p.suffix == ".py":
        stem = p.with_suffix("")
    elif name:
        stem = p / name
    else:
        stem = p.with_suffix("")
    if os.environ.get("PAPERSTYLE_OUT"):                       # previews: same name, another folder
        stem = Path(os.environ["PAPERSTYLE_OUT"]) / stem.name
    stem.parent.mkdir(parents=True, exist_ok=True)
    out = (stem.with_suffix(".pdf"), stem.with_suffix(".png"))
    place_better(fig)
    import matplotlib
    exact = {"savefig.bbox": "standard"} if getattr(fig, "_ps_label", None) else {}   # a paper figure keeps its LaTeX width
    with matplotlib.rc_context(exact):
        fig.savefig(out[0])
        fig.savefig(out[1], dpi=DPI)
    plt.close(fig)
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="the project's figure style")
    ap.add_argument("--mplstyle", nargs="?", const=str(STYLE), default="",
                    help=f"write the matplotlib stylesheet (default {STYLE.name}, next to this file)")
    a = ap.parse_args()
    if a.mplstyle:
        print("->", write_mplstyle(a.mplstyle))
    else:
        print("font:", use())
