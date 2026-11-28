# imagenet_best_vs_best.pdf (Fig. 11, supplementary)

Our model against CanViT-B on ImageNet-1k validation: top-1 accuracy after 1 to 21 glimpses for each glimpse policy. Panel
(a) shows the whole range and panel (b) the top of it enlarged.

| File | What it is |
|---|---|
| `plot_best_vs_best.py` | draws the figure |
| `paper_fig.py` | helpers that match the look of the line graph in the paper (Fig. 8): curves, axes, panel headings and the legend |
| `imagenet_cls20k.csv` | top-1 of each model and policy after 1 to 21 glimpses, on 50,000 images (columns `key`, `model`, `policy`, `glimpses`, `top1`, `images`, `scene`, `head`) |

`paper_fig.py` imports the style sheet from `../common/`.

## Run

    python plot_best_vs_best.py [OUTPUT_FOLDER]

This writes `imagenet_best_vs_best.pdf` and `.png` next to the script, or in `OUTPUT_FOLDER`, and prints the values it draws.

## Needs

Python 3.11 with Matplotlib 3.11.2 and NumPy 2.4.6. With these versions the output is identical to the figure in the paper.
