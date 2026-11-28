# One glimpse at the centre of mass of an object on NYUv2 (`com_glance`)

This experiment measures how much a model learns about an object from a single glimpse. For each of 5,507 objects in the
NYUv2 test images, each method takes one glimpse (or one point prompt) at the centre of mass (COM) of the ground-truth mask.
We score the predicted mask (IoU) and the depth inside the object. We compare our model with CanViT-B, DINOv3-B on the whole
scene, STT-B and SAM.

The experiment with several fixations in one glimpse (`../multi_fovea`) builds on this one. It uses the same objects, NYUv2
helpers, mask head and method wrappers.

The results are in `results/` (`table.md`, `table.tex` and `summary.json`).

## Files

| File | What it does |
|---|---|
| `select_objects.py` | selects the objects (`objects_test.json`, `objects_counts.json`) |
| `nyu.py` | NYUv2 helpers: the squares, the depth, the masks and the model paths |
| `methods.py` | a wrapper for each method, and the FLOP counter |
| `extract_feats.py` | extracts DINOv3 features of the NYUv2 squares |
| `heads.py`, `train_heads.py` | the mask head and the depth head, and their training |
| `eval_depth_test.py` | scores the depth head on the test images |
| `run_chain.sh` | runs the steps from the train features to the trained heads |
| `bench.py`, `run_sam.py` | run the benchmark for the feature methods and STT-B, and for SAM |
| `flops.py`, `flops_sam2.py` | count the GFLOPs of each method |
| `summarise.py` | writes the tables in `results/` from the per-object results |
| `figs/` | the figure scripts |
| `teaser3d_copy/` | three files from the teaser viewer that define the mask head we fine-tune |

`head_mask_nyu.json` and `head_depth_nyu.json` are the training records of the two heads. The weights are not in the
repository.

## What you need

Install torch, numpy, Pillow and scipy. SAM ViT-H needs the `segment_anything` package and SAM 2.1 needs a checkout of SAM 2.
The figures need matplotlib and seaborn.

The data, the models and the code of the other methods are not in the repository. Set these environment variables, which
are read by `../shared/paths.py` and listed in `../README.md`:

- `NYUV2_DIR`, `DINOV3_DIR` and `EXPERIMENTS_WORK` for every step
- `AVIT_MODELS` for our model (`every3_loop_512.pt`)
- `AVIT_RUN_720` and `AVIT_STATS_720` for the 720 px rows
- `CANVIT_DIR`, `STT_DIR`, `SAM_CKPT` and `SAM2_DIR` for the other methods

You also need the mask head of the teaser viewer at `$EXPERIMENTS_WORK/com_glance/teaser3d_copy/head_mask.pt`. The NYUv2
mask head is fine-tuned from it (see `teaser3d_copy/README.md`).

## How to run

Run these from this folder, with `W=$EXPERIMENTS_WORK/com_glance`:

    python select_objects.py                              # -> objects_test.json, objects_counts.json (already here)
    python extract_feats.py --split train                 # -> $W/feats/ (CPU)
    bash run_chain.sh                                     # the depth head, the test features, the mask head (CPU; PYTHON=...)
    python eval_depth_test.py                             # -> results/depth_test_dino.json
    python bench.py --methods ours512,canvit_full,canvit128,canvit256,canvit_full+128,dino512,stt512,stt720,stt1280 \
        --mask-head $W/head_mask_nyu.pt --depth-head $W/head_depth_nyu.pt --out $W/results/main.jsonl --device cuda
    python bench.py --methods ours512,dino512 --tag _teaserhead --mask-only \
        --mask-head $W/teaser3d_copy/head_mask.pt --depth-head $W/head_depth_nyu.pt --out $W/results/teaserhead.jsonl --device cuda
    python run_sam.py --out $W/results/sam.jsonl --device cuda
    python run_sam.py --model sam2.1_tiny --out $W/results/sam2.jsonl --device cuda
    python flops.py && python flops_sam2.py && python flops_sam2.py 12 --canvit2      # -> results/flops.json (CPU)
    python summarise.py                                   # -> results/summary.json, table.md, table.tex

`bench.py` and `run_sam.py` run on the CPU unless you pass `--device cuda`.

`bench.py` has more method names for the secondary rows of the table: `ours512_p3` (3 passes per glimpse), `ours720`,
`ours720_z0.5`, `ours720_z2` and `dino720`. The number after `z` is the factor by which the scene is reduced, so
`ours720_z0.5` is zoom 2 in the paper and `ours720_z2` is zoom 0.5.

The figure scripts are in `figs/`. Each one writes a `.pdf` and a `.png` next to itself, or in the folder you pass with
`--out-dir`. `iou_depth_vs_gflops.py` reads `results/summary.json`. `by_size.py` and `by_size_bars.py` read the per-object
results in `$W/results/`. `qualitative.py` reads `NYUV2_DIR` and the predictions saved with `--save-preds` (a list of object
indices) by `bench.py` and `run_sam.py`.

## Protocol

**Scene.** The centre 480 x 480 square of each 480 x 640 NYUv2 test image, resized with a bicubic filter to the input size
of each method.

**Objects.** `objects_test.json` lists 5,507 objects from all 654 test images. We exclude walls, floors and ceilings. An
object must have at least 80% of its area inside the square, cover 0.5 to 40% of the square, and have at least half of its
area in the Eigen rows. For 387 objects the COM is outside the mask.

**Methods.** Each method gets one glimpse or prompt at the COM.

- Our model is the 512 px model with 1 pass per glimpse.
- CanViT-B (released weights) has four rows: the full view (the 512 px scene reduced to a 128 px glimpse), a 128 px glimpse
  at the COM, a 256 px glimpse at the COM, and the full view followed by the 128 px glimpse.
- DINOv3-B runs on the whole 512 px scene.
- STT-B is fixated at the COM and returns the best of its 3 masks by predicted IoU.
- SAM ViT-H and SAM 2.1 tiny get one point at the COM and return the best mask by predicted score.

**Decoding.** Our model, CanViT-B and DINOv3-B all give 32 x 32 DINOv3 ViT-B/16 features. The same two frozen heads decode
all of them: `head_mask_nyu.pt`, prompted with the COM, and `head_depth_nyu.pt`. Both are trained on the NYUv2 train images.
STT-B and SAM use their own decoders.

**Scoring.** IoU compares the predicted mask with the ground truth at 480 px. Depth is scored inside the ground-truth mask,
within the Eigen rows, against the filled depth of NYUv2. We report AbsRel, RMSE and delta1, without scaling and with
per-object median scaling. Each metric is computed per object and then averaged. ± is the standard error over objects.

**Cost.** GFLOPs are counted with FlopCounterMode, with a multiply-add as 2 FLOPs. The shared heads are counted separately.

## Results

`results/table.md` has all the tables: overall, by object size, COM inside and outside the mask, paired differences, and
the secondary rows (the 720 px model and 3 passes).

With one glimpse at 19.7 GFLOPs, our model reaches an IoU of 0.611 and an AbsRel of 0.164. One CanViT-B glimpse (17.1 GFLOPs)
reaches an IoU of 0.562 to 0.618 and an AbsRel of 0.170 to 0.281, depending on the glimpse. DINOv3-B on the whole scene
(215.0 GFLOPs) reaches 0.677 and 0.107. STT-B at 512 px reaches an IoU of 0.605 and SAM ViT-H 0.616.

### Ours against STT-B at 512 px, under both mask heads

How our model compares with STT-B and SAM depends on the mask head. With the head fine-tuned on NYUv2, our model is level
with STT-B (0.611 against 0.605, a paired difference of +0.006 ± 0.003). With the mask head of the teaser viewer, which was
never trained on NYUv2, our model scores 0.419. DINOv3-B's own features score 0.451 with that head, so most of the gap comes
from the head and not from the features.

Both models see the same 512 px scene, fixation pixel and foveation pattern. They differ in the decoder. STT-B has its own
end-to-end decoder and returns the best of 3 masks. Our model gives features to a separate head that returns a single mask.
The NYUv2 head is in-domain supervision that STT-B and SAM do not have.

## Caveats

- **CanViT-B at the edges.** A COM glimpse that would cross an edge of the scene is moved inside. This affects 1,021 objects
  for the 128 px glimpse and 3,257 for the 256 px glimpse.
- **Wider view.** Our 512 px model sees the whole 480 px square resized to 512 px. This is a wider view than its training
  crops, so objects look smaller than in training.
- **Depth.** Depth is scored on the centre square against the filled depth, with no cap, so the numbers are not comparable
  with published NYUv2 results. The heads are light and serve as a common decoder, not as strong estimators.
- **Cost.** Our model (19.7 GFLOPs) costs slightly more than one CanViT-B glimpse (17.1) and much less than two (32.6). The
  GFLOPs of STT-B include its decoder. Those of our model and CanViT-B exclude the shared heads.
- **GPU and CPU.** The stored results were computed on the GPU, where our model runs in bf16. Against fp32 on the CPU, the
  IoU of an object differs by at most 0.012.
