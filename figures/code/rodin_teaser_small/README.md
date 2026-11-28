# rodin_teaser_small.pdf (Fig. 4)

The improvement in depth estimation after moving the fixation. The figure shows the foveated tokens, the picture from the
camera, and the 3D points coloured by how the depth error against Marigold changed after the second glimpse, with the colour
bar below.

| File | What it is |
|---|---|
| `build_pdf.py` | puts the three panels in a PDF as one picture and draws the bar and its labels as vectors |
| `fonts/IBMPlexSans-Regular.ttf` | the font of the bar labels (SIL Open Font License, `fonts/LICENSE.txt`) |

## Not in this folder

You cannot redraw the figure from this folder alone. `build_pdf.py` reads two files saved from the 3D viewer
(`viewers/teaser3d`):

- `rodin_3panels_4x.png`: the image panel, the picture from the camera and the 3D points as one picture, 7,220 x 2,991 px
  (28 MB), without the bar
- `rodin_improvement_bar.svg`: the bar, which the colours are taken from

We made them with "Save figure PNG" in the viewer at 4 times the screen resolution, with the page driven in a headless
browser at the window layout of the screen. The viewer settings were: the Rodin photograph, the 720 px model at 1 canvas
update per glimpse, two glimpses with the `tile128` token set, points coloured by the change in depth error against the
Marigold depth, the colour map "theme, dark middle" and full colour at a change of 0.28.

## Run

    python build_pdf.py FOLDER --out OUT --title "Depth error relative to Marigold" --left worse --right improved

`FOLDER` contains the two files above. The script writes `rodin_teaser.pdf` (the panels stored losslessly, 22 MB),
`rodin_teaser_small.pdf` (the file used in the paper, with the picture as a JPEG at 600 ppi, 2.1 MB) and
`rodin_teaser_preview.png` to `OUT`.

## Needs

Python 3.11 with Matplotlib 3.11.2, NumPy 2.4.6 and Pillow 13.0.0, and the programs `gs` (Ghostscript 10.06) and `pdftoppm`
(Poppler). With these versions and the two files, `rodin_teaser_small.pdf` is identical to the figure in the paper.
