"""The Rodin teaser figure as a PDF: the three panels as one picture at full resolution, the bar and its words as vectors.

    python build_pdf.py FOLDER --out OUTDIR --title "Depth error relative to Marigold" --left worse --right improved

FOLDER (default: this one) holds the two files read; --out is the folder for the three files written (default: FOLDER).
--title, --left and --right replace the bar's words taken from the SVG. Needs gs (Ghostscript) and pdftoppm (Poppler).

Reads (both saved from the 3D viewer, viewers/teaser3d; they are not in this folder, see README.md):
  rodin_3panels_4x.png        the image panel, the camera's picture and the 3D points, 7220 x 2991 px, no bar
  rodin_improvement_bar.svg   the bar: its colours (the gradient's stops) and its three texts are taken from here
  fonts/IBMPlexSans-Regular.ttf   (SIL Open Font License, fonts/LICENSE.txt)
Writes:
  rodin_teaser.pdf            7 in wide; the panels embedded as they are (lossless, 1031 px per inch), text in IBM Plex Sans
                              Regular, black, as text (the font is embedded)
  rodin_teaser_small.pdf      the paper's file: the same through Ghostscript with the picture as a high-quality JPEG at
                              600 px per inch
  rodin_teaser_preview.png    the PDF drawn at 300 px per inch, to look at
The bar's proportions are those of the viewer's "Save figure PNG" (barDims in viewer.html): the bar 94% of the width, the
title 2.4% of the width high, the end labels 7/8 of that.
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from PIL import Image

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("folder", nargs="?", default=str(HERE))
ap.add_argument("--out", default=None, help="folder for the three files written (default: FOLDER)")
ap.add_argument("--title", default=None, help="the bar's title (default: the SVG's)")
ap.add_argument("--left", default=None, help="the word at the bar's left end (default: the SVG's)")
ap.add_argument("--right", default=None, help="the word at the bar's right end (default: the SVG's)")
args = ap.parse_args()
D = Path(args.folder).resolve()
OUT = Path(args.out).resolve() if args.out else D
OUT.mkdir(parents=True, exist_ok=True)
Image.MAX_IMAGE_PIXELS = None
WIDTH_IN, BAR_SHARE, TEXT_SCALE, INK = 7.0, 0.94, 1.0, "#000000"

font_manager.fontManager.addfont(str(HERE / "fonts/IBMPlexSans-Regular.ttf"))
plt.rcParams.update({"font.family": "IBM Plex Sans", "pdf.fonttype": 42, "text.color": INK})

panels = np.asarray(Image.open(D / "rodin_3panels_4x.png").convert("RGB"))
svg = (D / "rodin_improvement_bar.svg").read_text()
stops = [tuple(int(v) / 255 for v in m) for m in re.findall(r'stop-color="rgb\((\d+),(\d+),(\d+)\)"', svg)]
texts = [t for t in re.findall(r"<text[^>]*>([^<]*)</text>", svg)]
title, left, right = texts[0].replace("&amp;", "&"), texts[1], texts[-1]
assert len(stops) >= 3 and len(texts) in (3, 4), (len(stops), texts)
mid = texts[2] if len(texts) == 4 else ""
title, left, right = args.title or title, args.left or left, args.right or right

W = WIDTH_IN
Hp = W * panels.shape[0] / panels.shape[1]
T = 0.024 * W * TEXT_SCALE; L = 0.875 * T; hb = 0.58 * T; bw = BAR_SHARE * W; x0 = (W - bw) / 2     # as barDims (inches here)
yT = 0.35 * T + T - 0.18 * T                       # from the block's top: the title's baseline,
yB = 0.35 * T + T + 0.3 * T                        # the bar's top,
yL = yB + hb + 0.2 * T + L - 0.18 * L              # the labels' baseline,
Hb = yB + hb + 0.2 * T + L + 0.35 * T              # and the block's height
H = Hp + Hb
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, Hb / H, 1, Hp / H]); ax.imshow(panels, interpolation="none"); ax.axis("off")
fy = lambda y: (Hb - y) / H                        # a distance from the block's top -> figure fraction
bar = fig.add_axes([x0 / W, fy(yB + hb), bw / W, hb / H])
xs = np.linspace(0, len(stops) - 1, 2048); S = np.asarray(stops)
grad = np.stack([np.interp(xs, np.arange(len(stops)), S[:, c]) for c in range(3)], 1)[None]
bar.imshow(grad, aspect="auto", interpolation="bilinear", extent=(0, 1, 0, 1)); bar.set_xlim(0, 1); bar.set_ylim(0, 1); bar.axis("off")
fig.add_artist(Rectangle((x0 / W, fy(yB + hb)), bw / W, hb / H, fill=False, edgecolor=(0, 0, 0, 0.35), linewidth=max(0.3, T * 72 / 40), transform=fig.transFigure))
fig.text(0.5, fy(yT), title, ha="center", va="baseline", fontsize=T * 72)
fig.text(x0 / W, fy(yL), left, ha="left", va="baseline", fontsize=L * 72)
fig.text((x0 + bw) / W, fy(yL), right, ha="right", va="baseline", fontsize=L * 72)
if mid:
    fig.text(0.5, fy(yL), mid, ha="center", va="baseline", fontsize=L * 72)
out = OUT / "rodin_teaser.pdf"
fig.savefig(out, dpi=600, metadata={"Title": "Active Vision Transformers teaser (Rodin)", "Creator": "build_pdf.py", "Producer": None, "CreationDate": None})
print(f"{out.name}: {W:.2f} x {H:.3f} in, title {T * 72:.1f} pt, labels {L * 72:.1f} pt, picture {panels.shape[1]} x {panels.shape[0]} px = {panels.shape[1] / W:.0f} px per inch")

small = OUT / "rodin_teaser_small.pdf"
subprocess.run(["gs", "-q", "-dNOPAUSE", "-dBATCH", "-dSAFER", "-sDEVICE=pdfwrite", "-dCompatibilityLevel=1.5", "-dAutoFilterColorImages=false",
                "-dColorImageFilter=/DCTEncode",
                "-dDownsampleColorImages=true", "-dColorImageDownsampleType=/Bicubic", "-dColorImageResolution=600", "-dColorImageDownsampleThreshold=1.0",
                "-dEmbedAllFonts=true", "-dSubsetFonts=true", f"-sOutputFile={small}",
                "-c", "<< /ColorImageDict << /QFactor 0.15 /Blend 1 /HSamples [1 1 1 1] /VSamples [1 1 1 1] >> >> setdistillerparams", "-f", str(out)], check=True)
subprocess.run(["pdftoppm", "-r", "300", "-png", "-singlefile", str(out), str(OUT / "rodin_teaser_preview")], check=True)
for p in (out, small):
    print(f"{p.name}: {p.stat().st_size / 1e6:.1f} MB")
