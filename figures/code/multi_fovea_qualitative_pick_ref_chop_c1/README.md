# multi_fovea_qualitative_pick_ref_chop_c1.pdf (Fig. 7)

Our model and STT-B on three NYUv2 test objects. The figure shows the ground truth, and the tokens and the mask of each model
for a single fovea, overlapping foveas and a multi-fovea tiling.

| File | What it is |
|---|---|
| `multi_fovea_qualitative.py` | draws the figure |
| `mf_figstyle.py` | the colours of the token boxes and the masks |
| `paperstyle.py` | the earlier style file that this figure was drawn with. It differs from `../common/paperstyle.py` and is kept here so that the figure stays the same |
| `data/qualitative_s512_pick.npz` | the three objects: the image, the ground-truth mask, the four fixations, the token boxes of the three kinds of input and the masks of both models (480 px), with their IoU and token counts |

The data file was made by `experiments/multi_fovea/figures/make_qualitative_data.py` from the masks that
`experiments/multi_fovea/mf_run.py --save-preds` saves. The three objects are the table, a refrigerator and the window. We
picked the refrigerator by hand to show a failure of STT-B where our model does well, so the rows are not typical.

## Run

    python multi_fovea_qualitative.py --scene 512 --model ours512 --data-tag pick --no-iou --style ref --chop --rules \
        --contrast 1 --outdir OUT
    python ../common/shrink_pdf.py OUT/multi_fovea_qualitative_pick_ref_chop_c1.pdf OUT/step1.pdf \
        --dpi 1083 --threshold 2000 --quality 92
    python ../common/shrink_pdf.py OUT/step1.pdf OUT/final.pdf --dpi 722 --threshold 1200 --quality 92

The first command writes `multi_fovea_qualitative_pick_ref_chop_c1.pdf` (25.5 MB, every picture stored losslessly) and a
`.png`. The two `shrink_pdf.py` passes give the file used in the paper (2.6 MB). The first stores the token panels at 1,083
ppi and the second the photographs at 722 ppi. Text, markers and box outlines are not changed.

## Needs

Python 3.11 with Matplotlib 3.11.2, NumPy 2.4.6, seaborn 0.13.2 and Pillow 13.0.0. `shrink_pdf.py` needs PyMuPDF. The style
file uses TeX Gyre Termes if it is installed as a system font and Nimbus Roman otherwise. The figure in the paper is in
Nimbus Roman. With these versions, `OUT/final.pdf` is identical to the figure in the paper.

The options `--gflops header` and `--gflops panel` read result files of the experiment that are not in this folder. The
figure in the paper does not use them.
