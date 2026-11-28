"""The one method -> (name, colour, marker) mapping of the com_glance figures, in the paper's style.

The style is the shared module experiments/shared/paperstyle.py: Times-like font (TeX Gyre Termes, or Nimbus Roman), the
seaborn paper/whitegrid theme, the Paired palette with one colour and marker per method, DINOv3 as a dashed
0.3-grey line, titles 8 pt, labels and ticks 7 pt, a frameless 7 pt legend, PDF and PNG at 300 dpi. Importing this module
imports paperstyle, which sets the theme and the font.

Colours and markers (paperstyle keys): ours = "ours"; CanViT-B full view "canvit", 128 px at the COM "canvit_alt", 256 px
"canvit_alt2", full view + 128 px "canvit_alt3"; STT-B "stt" (512 px scene; 720 and 1280 px scenes the same colour with
other markers); SAM ViT-H "sam"; SAM 2.1 tiny "sam_alt"; DINOv3 the dashed grey reference (a grey star where a line does not
fit). The 720 px model and the 3-pass row are appendix-table only (APPENDIX).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared"))     # experiments/shared/: paperstyle.py, paths.py
import paperstyle as ps  # noqa: E402  (sets the theme and the font)

# key: (display name, paperstyle key, marker override or None)
METHODS = {
    "ours512": ("Ours, 1 glimpse at the COM", "ours", None),
    "canvit_full": ("CanViT-B, full view", "canvit", None),
    "canvit128": ("CanViT-B, 128 px glimpse at the COM", "canvit_alt", None),
    "canvit256": ("CanViT-B, 256 px glimpse at the COM", "canvit_alt2", None),
    "canvit_full+128": ("CanViT-B, full view + 128 px (2 glimpses)", "canvit_alt3", None),
    "stt512": ("STT-B at the COM, 512 px scene", "stt", None),
    "stt720": ("STT-B at the COM, 720 px scene", "stt", "<"),
    "stt1280": ("STT-B at the COM, 1280 px scene", "stt", ">"),
    "sam_vit_h": ("SAM ViT-H, point at the COM", "sam", None),
    "sam2.1_tiny": ("SAM 2.1 tiny, point at the COM", "sam_alt", None),
    "dino512": ("DINOv3-B, whole scene", "dinov3", None),
}
APPENDIX = {"ours512_p3", "ours720", "ours720_z0.5", "ours720_z2", "dino720"}
NAME = {k: v[0] for k, v in METHODS.items()}
COLOUR = {k: ps.METHODS[v[1]]["color"] for k, v in METHODS.items()}


def point(m, **kw):
    """ps.point for method m (with its marker override)."""
    _, key, mk = METHODS[m]
    if mk:
        kw.setdefault("marker", mk)
    return ps.point(key, **kw)


def handle(m, **kw):
    """A legend handle (a marker, no line) for method m."""
    import matplotlib.pyplot as plt
    return plt.Line2D([], [], **point(m, **kw))
