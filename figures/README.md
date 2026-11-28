# Figures from the paper

This folder contains the 16 figure files used in the paper and the code for seven of them. To keep the repository small,
the photographs in the six largest files are stored at about 220 ppi. Lines and text are unchanged.

| File | In the paper | What it shows | Made with |
|---|---|---|---|
| `teaser_final.pdf` | Fig. 1 | runtime of one glimpse against DINOv3 on three devices, and aViT with the VGGT-Ω encoder running live on a phone | a slide, with the runtime chart in the style of `code/common/` |
| `method.pdf` | Fig. 2 | inference with aViT on a video sequence | a slide |
| `avit_vs_canvit_horsejump_carried.pdf` | Fig. 3 | aViT and CanViT-B on a video, with the canvas kept between frames | `code/avit_vs_canvit_horsejump_carried/` |
| `rodin_teaser_small.pdf` | Fig. 4 | the depth error falling after a second glimpse | `code/rodin_teaser_small/` |
| `zoom_train_BRoPE_eval_hatch_same.pdf` | Fig. 5 | segmentation at several zoom factors, with RoPE and with STT's learned positions | no code here |
| `pentagon_carry_theme.pdf` | Fig. 6 | how much of each teacher's performance aViT keeps, with the canvas kept between frames | `code/pentagon_theme/` |
| `multi_fovea_qualitative_pick_ref_chop_c1.pdf` | Fig. 7 | aViT and STT-B with one fovea, overlapping foveas and a tiling | `code/multi_fovea_qualitative_pick_ref_chop_c1/` |
| `compute_pixels_memory_latency_theme.pdf` | Fig. 8 | glimpse strategy, pixel budget, memory and latency | `code/compute_pixels_memory_latency_theme/` |
| `teacher-student-distillation.pdf` | supplement | the teacher and the student during training | a drawing |
| `multifovea_strategies.pdf` | supplement | the object-centred glimpse strategies | no code here |
| `imagenet_best_vs_best.pdf` | supplement | ImageNet classification against CanViT-B | `code/imagenet_best_vs_best/` |
| `pentagon_reset_theme.pdf` | supplement | the same as Fig. 6, with the canvas reset at every frame | `code/pentagon_theme/` |
| `tiling_diagram_pink.pdf` | supplement | how a tiling is built for two fixations | no code here |
| `multi_fovea_mean_bars_from40_theme.pdf` | supplement | the numbers behind Fig. 7 | no code here |
| `memory_lag_theme.pdf` | supplement | how far the kept canvas lags behind a moving scene | no code here |
| `object_rmse_scannetv2_theme.pdf` | supplement | depth error on ScanNetv2 objects, with the canvas kept and reset | no code here |

## The code

Each folder in `code/` has a README that says what the script reads and writes, which packages it needs and how to run it.
With the package versions listed there, all seven figures come out identical to the ones in the paper. Fig. 3 and Fig. 4
start from pictures saved with the viewer in `viewers/teaser3d`. These pictures are not in the repository. The two READMEs
describe how they were made.

`code/common/` contains the style sheet that the graphs in the paper share (`paperstyle.py`, with its colours, fonts and
colour maps), made by Justine Giroux. It also contains `shrink_pdf.py`, which stores the photographs in a figure at a lower
resolution and leaves lines and text unchanged.
