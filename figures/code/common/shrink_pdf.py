"""Make a figure PDF smaller by storing its pictures at a sensible resolution, leaving text and vector drawing untouched.

Matplotlib embeds every picture losslessly at the resolution it was given, so a figure built from 1024 px pictures
shown 0.8 in wide holds them at over 1,200 ppi. This replaces each such picture in place: every RGB picture without
transparency whose resolution, at the size it is drawn on the page, is above --threshold ppi is resampled (Lanczos) to
--dpi ppi and stored as JPEG at --quality with full-resolution colour (4:4:4). Only the picture objects change: the
page's drawing commands, text, lines, markers, transparent layers and smaller pictures are left exactly as they were.

    python shrink_pdf.py IN.pdf OUT.pdf [--dpi 600] [--threshold 650] [--quality 92]

The page is the figure's own size, so "ppi" is at 100% scale; the paper includes these figures at about that size
(full text width, 6.875 in). Needs PyMuPDF and Pillow.

(PyMuPDF's own Document.rewrite_images was tried first; it also rewrites the page's drawing commands and turned the
white fixation dots of the multi-fovea figure black, so it is not used.)
"""
import argparse
import io
import os

import pymupdf
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("inp")
ap.add_argument("out")
ap.add_argument("--dpi", type=float, default=600, help="resolution to store pictures at, at the size they are drawn")
ap.add_argument("--threshold", type=float, default=650, help="only pictures above this resolution are replaced")
ap.add_argument("--quality", type=int, default=92, help="JPEG quality")
a = ap.parse_args()

doc = pymupdf.open(a.inp)
done = set()
for page in doc:
    for xref, smask, w, h, bpc, cs, *_ in page.get_images(full=True):
        if xref in done or smask or bpc != 8 or cs not in ("DeviceRGB", "ICCBased"):
            continue
        rects = page.get_image_rects(xref)
        if not rects:
            continue
        ppi = max(w / (r.width / 72) for r in rects)                    # the largest size it is drawn at decides
        if ppi <= a.threshold:
            continue
        pix = pymupdf.Pixmap(doc, xref)
        if pix.n != 3 or pix.alpha:
            continue
        im = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        k = a.dpi / ppi
        size = (max(1, round(w * k)), max(1, round(h * k)))
        buf = io.BytesIO()
        im.resize(size, Image.LANCZOS).save(buf, "JPEG", quality=a.quality, subsampling=0, optimize=True)
        doc.update_stream(xref, buf.getvalue(), compress=False)
        for key, val in (("Filter", "/DCTDecode"), ("DecodeParms", "null"), ("ColorSpace", "/DeviceRGB"),
                         ("BitsPerComponent", "8"), ("Width", str(size[0])), ("Height", str(size[1]))):
            doc.xref_set_key(xref, key, val)
        done.add(xref)
        print(f"  picture {xref}: {w}x{h} px at {ppi:.0f} ppi -> {size[0]}x{size[1]} px at {a.dpi:.0f} ppi, JPEG q{a.quality}")
doc.save(a.out, garbage=4, deflate=True)
print(f"{a.inp}: {os.path.getsize(a.inp) / 1e6:.1f} MB -> {a.out}: {os.path.getsize(a.out) / 1e6:.1f} MB ({len(done)} pictures replaced)")
