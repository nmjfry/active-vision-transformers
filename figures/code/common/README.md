# common: the style sheet for the graphs and the PDF shrinker

Files shared by several figures. Each figure script finds them with a `sys.path` line relative to its own folder.

| File | What it is |
|---|---|
| `paperstyle.py`, `colours.py` | the figure style of the paper: font, sizes, lines, axes and one colour per model (`import paperstyle as ps; ps.use()`) |
| `style.json`, `palette.json`, `palette_edits.json` | the settings of the style: the tokens in use, the model colours and the colours picked by hand |
| `paperstyle.mplstyle` | the same settings for `plt.style.use()`. Write it with `python paperstyle.py --mplstyle`. `ps.use()` warns if it is out of date |
| `fonts/` | TeX Gyre Termes, which `ps.use()` registers with Matplotlib (GUST Font License, `fonts/GUST-FONT-LICENSE.txt`) |
| `cmaps/` | colour maps as 256 rows of r g b: `batlow`, `lipari` and `navia` (F. Crameri's scientific colour maps, MIT, `LICENSE.txt`), `thermal` (cmocean, MIT, `LICENSE_cmocean.txt`), and `canvas`, `canvas_cool`, `canvas_warm` and `goldfish`, made for the paper. `scene_colours.npy` is read for the mask colour |
| `shrink_pdf.py` | makes a figure PDF smaller. It stores the photographs as JPEG at a given resolution and leaves text and vector drawing unchanged |

`compute_pixels_memory_latency_theme`, `pentagon_theme` and `imagenet_best_vs_best` use this style sheet. Two other figures
were drawn with earlier style files, which are kept in their own folders so that those figures stay as they are in the paper
(`multi_fovea_qualitative_pick_ref_chop_c1/paperstyle.py`, `avit_vs_canvit_horsejump_carried/paper_style.py`).

The style sheet needs Matplotlib and NumPy, and seaborn only for its `mako` and `rocket` colour maps. `shrink_pdf.py` needs
PyMuPDF and Pillow.

    python shrink_pdf.py IN.pdf OUT.pdf [--dpi 600] [--threshold 650] [--quality 92]
