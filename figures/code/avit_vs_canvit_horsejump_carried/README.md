# avit_vs_canvit_horsejump_carried.pdf (Fig. 3)

Our model and CanViT-B on the DAVIS clip horsejump-high, with the canvas kept between frames. For three frames, the figure
shows what each model reads, and the depth and object mask decoded from the features of CanViT-B, our model and the DINOv3
teacher.

| File | What it is |
|---|---|
| `compose.py` | puts the pictures on a grid with their headings |
| `paper_style.py` | the earlier style file that this figure was drawn with. It differs from `../common/paperstyle.py` and is kept here so that the figure stays the same |

## Not in this folder

You cannot redraw the figure from this folder alone. `compose.py` reads a folder of pictures saved from the 3D viewer
(`viewers/teaser3d`, "Save pictures to a folder"). The pictures are named `frame<t>_after<k>glances_<row>_<map>.png`, for
the rows `avit_carried`, `canvit_carried` and `dinov3` and the maps `input`, `depth` and `mask`. The folder also contains
`metrics.csv` and `info.json`.

We made the pictures for the paper in the viewer with these settings:

- DAVIS horsejump-high, 19 frames between 5 and 49, one click and one prompt per frame at the same place for both models.
  Both models keep their canvas from frame to frame.
- Our model: the 512 px model, 1 canvas update per glimpse, tiled tokens.
- CanViT-B: the released weights fine-tuned on SA-V, two glimpses at each click (the whole scene, then a window of half the
  scene at the click).
- Pictures saved at 1,024 px (2 times the scene), token boxes on a black backdrop (line width 2, gap 7.5), box colours in
  reverse order, mask colour `#f97777`, depth colour map "theme".

The figure shows frames 14, 20 and 35. The GFLOPs in the headings are means over the 19 frames.

## Run

    python compose.py --export FOLDER --out OUT/full
    python ../common/shrink_pdf.py OUT/full.pdf OUT/avit_vs_canvit_horsejump_carried.pdf --dpi 656 --threshold 700 --quality 92

`FOLDER` contains the saved folder `horsejump-high_*`. `compose.py` writes `OUT/full.pdf` (16.5 MB, every picture at 1,024
px) and `OUT/full.png`. Give an absolute path for `--out`, because a relative one is taken from the script folder.
`shrink_pdf.py` then stores each picture as a 512 px JPEG, which gives the file used in the paper (1.6 MB).

## Needs

Python 3.11 with Matplotlib 3.11.2, NumPy 2.4.6, seaborn 0.13.2 and Pillow 13.0.0. `shrink_pdf.py` needs PyMuPDF. The style
file uses TeX Gyre Termes if it is installed as a system font and Nimbus Roman otherwise. The figure in the paper is in
Nimbus Roman. With these versions and the same pictures, the output is identical to the figure in the paper.
