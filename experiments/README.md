# Paper experiments

This folder contains the evaluation code and the result tables for two experiments on NYUv2 from the paper. See the README
in each folder for what the experiment measures, how to run it and where the results are.

| Folder | |
|---|---|
| `com_glance/` | One glimpse at the centre of mass of an object. Compares our model with CanViT-B, DINOv3-B, STT-B and SAM on the mask and the depth of the object. |
| `multi_fovea/` | Several fixations in one glimpse. Compares our model with STT-B on the mask IoU of an object, with 1, 2 and 4 fixations. |
| `shared/` | The depth head, the figure style and `paths.py`, which reads the settings below. |

`multi_fovea` builds on `com_glance`. It uses the object list, the NYUv2 helpers, the mask head and the single-fovea methods
from that folder, so run `com_glance` first.

## Settings

The repository does not include NYUv2, any weights (the trained heads, the files of our model, STT-B, SAM, CanViT-B) or the
code of the other methods. Tell the scripts where they are with environment variables. Only `shared/paths.py` reads them.
If a script needs a setting that is not set, it stops and names the setting before it computes anything. You only need the
settings for the parts you run.

| Setting | Points to |
|---|---|
| `NYUV2_DIR` | the NYUv2 labelled set in the layout that `com_glance/nyu.py` reads: `rgb/`, `depth/`, `instance/` (one file per image), `splits.json`, `instances.json`, `classes.json` |
| `DINOV3_DIR` | folder with the DINOv3 ViT-B/16 weights |
| `AVIT_MODELS` | folder with the two inference files of our model used in the experiments: `every3_loop_512.pt` and `every3_loop_720.pt` |
| `AVIT_RUN_720` | checkpoint (`last.pt`) of the 720 px model |
| `AVIT_RUN_720_TILE` | checkpoint of the 720 px model fine-tuned on glimpses with several fixations (`multi_fovea` only) |
| `AVIT_RUN_720_TILELV` | checkpoint of the same fine-tune with level sets (`multi_fovea` only) |
| `AVIT_STATS_720` | statistics file of the 720 px models, `stats_t720.pt` |
| `STT_DIR` | Segment This Thing: its code in `code/` and the released weights `stt-b-qbkbmb5qsb4q2.pth` |
| `CANVIT_DIR` | CanViT-B: its code in `code/` (`canvit_min.py`) and the released weights in `canvit/model.safetensors` |
| `SAM_CKPT` | the Segment Anything ViT-H checkpoint `sam_vit_h_4b8939.pth` |
| `SAM2_DIR` | a checkout of SAM 2 with `checkpoints/sam2.1_hiera_tiny.pt` |
| `EXPERIMENTS_WORK` | a folder for the files that the experiments write and that are not kept in the repository |
| `AVIT_CODE` | optional: folder that contains the `avit` package (default: this repository) |

Under `EXPERIMENTS_WORK`, each experiment has its own sub-folder:

- `com_glance/` holds the cached DINOv3 features (`feats/`), the trained heads (`head_mask_nyu.pt`, `head_depth_nyu.pt`),
  `teaser3d_copy/head_mask.pt`, the saved predictions (`preds/`, `preds_ours1/`, `preds_sam/`) and the per-object results
  (`results/*.jsonl`).
- `multi_fovea/` holds the saved masks (`preds/`) and the per-object results (`results/raw/*.jsonl`,
  `results/per_object_s*.csv`).
- `shared/` holds `depth_head.pt`, if it is not next to `shared/depth_head.py`.

## Running

You need Python with torch, numpy, Pillow and scipy. SAM also needs `segment_anything`, and the figure scripts need
matplotlib, seaborn and pandas. Run the scripts of an experiment from its own folder. The commands are in the README of
each experiment.

The scripts save the files that are kept in the repository (`results/`, `checks/`) next to themselves, and everything else
under `EXPERIMENTS_WORK`. The rendered figures are not kept in the repository. The figure scripts save next to themselves,
or in the folder you pass as `--out-dir`. Starting from this folder:

    python multi_fovea/figures/multi_fovea_iou.py [--scene 720] [--free-y] [--stt-tile-rule side]   # from results/summary_s*.csv
    cd com_glance
    python figs/iou_depth_vs_gflops.py                    # from results/summary.json
    python figs/by_size.py; python figs/by_size_bars.py   # need EXPERIMENTS_WORK; by_size_bars also writes results/by_size_geomean.json
    python figs/qualitative.py                            # needs EXPERIMENTS_WORK and NYUV2_DIR

The script for the qualitative `multi_fovea` figure in the paper is in
`figures/code/multi_fovea_qualitative_pick_ref_chop_c1/`, at the top of the repository.
