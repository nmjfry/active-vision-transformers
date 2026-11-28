# Active Vision Transformers (aViT)

aViT turns a pretrained vision transformer into an active one: it reads a scene through foveated glimpses and writes each
glimpse into a memory, the canvas, where the backbone's dense features of the whole scene build up. A glimpse is at most 172
tokens around a fixation, fine at the fixation and coarse further out (77 of them fall inside a 512 px scene on average), so it
costs a small part of running the backbone on the whole frame: 17.3 GFLOPs for a glimpse of a 512 px scene with a DINOv3
ViT-B/16 encoder, against 215 GFLOPs for DINOv3 ViT-B/16 on the scene. After any glimpse, each canvas cell holds the model's prediction of the backbone's feature of its 16 px
patch, so a downstream task can read the canvas in place of the backbone's output. The canvas is carried from glimpse to
glimpse and from one video frame to the next.

Where the glimpses go is not part of the model. The caller gives the fixations: a schedule, a detector's boxes, a person's
gaze. The model is trained with random fixations and accepts any place in the scene.

This repository holds the package `avit`, its trainer, and the benchmark that scores trained models (`benchmark/`).

## The model

A forward pass has three stages (`avit/fovea.py`, `avit/encoder.py`, `avit/canvas.py`).

1. **Foveate.** A glimpse at a fixation is Segment This Thing's pattern of 172 square boxes in five levels, 16 px at the
   fixation and 128 px at the edge of a 1,280 px field. Each box is averaged down to 16 x 16 px, so every token holds the same
   number of values. Boxes outside the scene are dropped.
2. **Encode.** The backbone, started from its released weights and fine-tuned, runs on the glimpse's tokens. Each token's
   position is its box centre measured from the fixation.
3. **Update the canvas.** The canvas has one cell per 16 px patch of the scene, as wide as the backbone's features. The
   tokens read the canvas (cross-attention), pass through two transformer layers, and are written back to it
   (cross-attention from the cells to the tokens); every cell is then rescaled to RMS 1. The read and the write place tokens
   and cells in the scene with CanViT's scene-relative RoPE. The read-out is one LayerNorm: each cell is the model's
   prediction of the backbone's feature of its patch.

## Install

    pip install -e .

The package needs `torch`, `numpy` and `pillow` (tested with Python 3.11, torch 2.9, numpy 2.4 and pillow 13). The scripts
(`train_canvas.py` and the others) are run from the repository's folder. `prepare_sav.py` also needs `opencv-python`
(`pip install -e ".[data]"`). The benchmark has its own environment (`benchmark/README.md`).

A model starts from a backbone's released weights, which you download yourself. For the default, DINOv3 ViT-B/16, accept
Meta's DINOv3 License on Hugging Face and download `facebook/dinov3-vitb16-pretrain-lvd1689m` (`config.json` and
`model.safetensors` in one folder). A backbone's licence also applies to the models trained from it.

## Running a trained model

```python
import avit

model = avit.load("runs/avit512_s0/best.pt", stats="runs/stats_dinov3_vitb16_crop512.pt")
scene = avit.scene_from_image("photo.jpg", model.frame)       # (3, 512, 512) uint8: the scene in the model's frame
out = model.run(scene, fixations=[(256, 256), (100, 400)])    # (x, y) in px of the scene
out["features"]   # (1, 2, 32, 32, 768): the backbone's patch features of the scene, after 1 and 2 glimpses
out["canvas"]     # (1, 2, 1040, 768): the 16 register cells, then the 32 x 32 cells row-major
nxt = model.run(next_frame, fixations=[(300, 200)], canvas=out["last"])   # carry the canvas to the next frame
```

`avit.load` takes a training checkpoint with the statistics file its run used, or an inference file made by `export.py`,
which carries its statistics. Scenes and fixations can be batched, `(B, 3, S, S)` and `(B, K, 2)`. `zoom=z` runs the glimpses
at the paper's zoom factor: z = 2 gives boxes of half their size over half the field, z = 0.5 boxes twice as large over twice
the field. The docstring of `avit/inference.py` has the rest.

## Data

The models are trained on SA-V's training videos. `prepare_sav.py` makes the folder the trainer reads from the downloaded
tars: every 4th frame of each video (6 fps), the long side at most 1,280 px, and an index of the frames.

    python prepare_sav.py --raw RAW --tars sav_000,sav_001,sav_002,sav_003,sav_004,sav_005,sav_006,sav_007 --out SAV

The paper's models used the eight tars above (7,376 videos, 613,664 frames). Every 20th video is held out for validation.
Any folder in the same layout works (`avit/data.py`): `SAV/index_train.json` and `SAV/train/JPEGImages/<video>/<frame>.jpg`.

## Training

With `SAV` the prepared folder and `DV3` the folder of DINOv3 ViT-B/16's weights:

    python train_canvas.py --name avit512_s0 --data $SAV --weights $DV3 --stats runs/stats_dinov3_vitb16_crop512.pt

This trains the model the paper describes: 100,000 steps at batch 32 on 512 px scenes, about 22 hours on one GH200. The
paper's smaller models use `--steps 20000 --batch 8`, which takes about 80 minutes and 12 to 13 GB on an RTX 5090. The encoder
starts from the backbone's weights and the canvas model from random weights; both train together. The target is the
frozen backbone's feature map of the whole scene, standardised per position and channel, and the loss is the mean squared
error of the canvas's read-out after every trained glimpse (1.0 is the loss of predicting the mean everywhere).

The first run fits the standardisation statistics on 2,048 training scenes when the `--stats` file does not exist yet. A run
writes `runs/<name>/` with `args.json`, `metrics.jsonl` (one line per validation), `best.pt`, `last.pt` and `DONE`; the same
command again resumes from `last.pt`. `slurm/train.sbatch` runs the trainer as a Slurm job.

| `--frame` | Scene | Canvas |
|---|---|---|
| `crop512` (default) | a 512 px square cut at native resolution from the frame's 720 px square | 32 x 32 cells |
| `720` | the frame's 720 px square (a square of its short side) | 45 x 45 cells |

### Options

Every option has the paper's value by default. Boolean options also have a `--no-` form.

**The run**

| Option | Default | |
|---|---|---|
| `--name` | required | the run's name; it is written to `<out-root>/<name>` |
| `--out-root` | `runs` | where runs are written |
| `--data` | required | the prepared SA-V folder |
| `--weights` | required | the backbone's weights folder |
| `--backbone` | `dinov3_vitb16` | the encoder and the teacher together ("Other backbones") |
| `--stats` | required | the target's standardisation statistics |
| `--fit-stats-if-missing` | 2048 | fit the statistics on this many scenes when the file is missing (0: never) |
| `--frame` | `crop512` | the scene and canvas size (table above) |
| `--seed`, `--steps`, `--batch`, `--workers` | 0, 100000, 32, 8 | |
| `--val-every`, `--val-scenes`, `--log-every` | 500, 64, 50 | validation and logging |

**Training sequences**

| Option | Default | |
|---|---|---|
| `--video-mix` | 0.5 | the share of steps that train on a video clip; the rest train on still scenes |
| `--glimpses` | 8 | trained glimpses of a still scene |
| `--warm-max` | 8 | up to this many glimpses without gradients before them |
| `--p-stay` | 0.3 | probability that a glimpse stays at the fixation of the one before |
| `--vid-frames`, `--vid-warm` | 6, 4 | trained frames of a clip, one glimpse each; up to this many frames without gradients before them |
| `--vid-steps`, `--vid-p` | `0,1,2`, `0.2,0.4,0.4` | how many frames apart a clip's frames are at 6 fps, and their probabilities |
| `--zoom-in-out` | on | each glimpse at zoom 1 with probability 1/3, else at a random zoom between 1/2 and 2 |
| `--loops` | 2 | each glimpse updates the canvas 1 to 1 + N times |
| `--loops-last` | off | only the canvas after a glimpse's last update is scored |
| `--damage` | 0.15 | probability that a sequence's canvas is damaged before one trained glimpse |
| `--damage-kinds` | `noise,reset,shift` | the kinds of damage drawn from |
| `--p-return`, `--p-rep`, `--rep-max`, `--p-cut` | 0, 0, 7, 0 | further events in a still scene: a return to the first fixation, a glimpse repeated without gradients, a change of scene |

**Optimiser**

| Option | Default | |
|---|---|---|
| `--lr` | 5e-4 | the canvas model |
| `--lr-enc` | 2e-5 | the encoder |
| `--lr-pre` | 1e-4 | the token block's gates train at 10 times this, without weight decay |
| `--unf` | all | the number of the encoder's last layers that are trained |
| `--wd`, `--warmup`, `--clip` | 0.05, 500, 1.0 | weight decay, warm-up steps, gradient clipping |
| `--dmap-w` | 1.0 | weight of a second loss, on the map that writes teacher features into cells |

**Positions**

| Option | Default | |
|---|---|---|
| `--rope-scale` | 8 | the read's, the write's and the token block's positions are multiplied by this before RoPE |
| `--rope-loc` | 0 | above 0: position-only query and key terms in the read and the write, started at this value |
| `--rope-loc-fixed` | off | those terms held at their start value |
| `--tb-rope` | `2d` | RoPE in the token block: `none`, `2d`, or `every3` (every third pair turned by the box size) |
| `--tb-pos-glimpse` | on | the token block's positions measured from the fixation |
| `--rw-rope-size` | off | every third pair of the read's and the write's RoPE turned by the box size |
| `--enc-pos` | `fixation` | the encoder's positions: from the `fixation`, or in the `scene` from its centre or its `corner` |
| `--enc-rope-size` | off | a rotation by the box size in the encoder's RoPE |
| `--enc-rope-size-pairs` | `add` | which pairs carry it: `add`, `every3` or `slow` |
| `--enc-rope-size-pmin`, `--enc-rope-size-pmax` | 2, 32 | the range of its periods |
| `--size-term` | off | each token's box side as a learned term added to its features |
| `--size-in-encoder` | off | with `--size-term`: added before the backbone's first layer |

**The canvas and its update**

| Option | Default | |
|---|---|---|
| `--cdim` | the backbone's width | the width of a canvas cell (or 1024) |
| `--head-ln` | on | the read-out is a LayerNorm only; without it, a LayerNorm and a linear map |
| `--rescale` | `cell` | after each write, every `cell` is brought to RMS 1; or one factor per `scene`; or `none` |
| `--null` | off | a null slot in the write, so that a cell can take nothing from a glimpse |
| `--canvas-read` | on | the tokens read the canvas before the token block |
| `--block-depth` | 2 | the token block's layers (0: no token block) |
| `--block-qknorm`, `--block-gates` | on, on | a LayerNorm on the token block's queries and keys; its learned gates |
| `--write-plain` | off | the write as a standard cross-attention layer |
| `--write-plain-mlp` | on | with `--write-plain`: its MLP |

**Several fixations in one glimpse** ("Several fixations" below)

| Option | Default | |
|---|---|---|
| `--finetune-from` | | a finished run's `last.pt` to start from, with a new optimiser |
| `--ft-lr-scale` | 0.3 | the learning rates of a fine-tune are multiplied by this |
| `--tile` | off | every training glimpse is built from 1 to 4 fixations |
| `--tile-probs` | | the probabilities of the ways of combining them |
| `--tile-zoom1` | 0.5 | probability that such a glimpse is at zoom 1 |
| `--tile-cap` | 688 | the most tokens such a glimpse may have |
| `--tile-levels` | | also train on parts of the pattern; five probabilities |
| `--tile-plain` | 0.15 | with `--tile-levels`: the share of ordinary glimpses |

**A CLS output** ("A CLS output" below)

| Option | Default | |
|---|---|---|
| `--cls-out` | `none` | predict the teacher's CLS token from the `glimpse`'s CLS, the `canvas`, or `both` |
| `--cls-acc` | off | keep a running average of the evidence over glimpses |
| `--cls-grad`, `--cls-w` | off, 1.0 | the CLS loss also trains the model, with this weight |
| `--cls-boxes` | off | with `canvas` or `both`: also predict the CLS of a box of the scene |
| `--cls-only` | off | with `--finetune-from`: train only the CLS read-out of a finished run |

## Other backbones

One model does two jobs. As the encoder, its layers, started from its weights, run on a glimpse's tokens. As the teacher,
the same model, frozen, runs on the whole scene, and its patch features are the target. `--backbone NAME` changes both.

| `--backbone` | Model | Width | The weights folder holds | Licence |
|---|---|---|---|---|
| `dinov3_vitb16` (default) | DINOv3 ViT-B/16 | 768 | `config.json`, `model.safetensors` (Hugging Face `facebook/dinov3-vitb16-pretrain-lvd1689m`) | DINOv3 License |
| `dinov3_vits16`, `dinov3_vitl16`, `dinov3_vith16plus` | DINOv3 ViT-S/16, ViT-L/16, ViT-H+/16 | 384, 1024, 1280 | the same files of their Hugging Face repositories | DINOv3 License |
| `dinov2_vitb14_reg` | DINOv2 ViT-B/14 with registers | 768 | `dinov2_vitb14_reg4_pretrain.pth` (Meta's DINOv2 release) | Apache 2.0 |
| `pe_spatial_b16` | Perception Encoder PE-Spatial-B16-512 | 768 | `PE-Spatial-B16-512.pt` (Hugging Face `facebook/PE-Spatial-B16-512`) | Apache 2.0 |
| `cradio_v3_b` | C-RADIOv3-B | 768 | `model.safetensors` (Hugging Face `nvidia/C-RADIOv3-B`) | NVIDIA Open Model License |
| `ibot_vitb16`, `ibot_vitb16_in22k` | iBOT ViT-B/16 | 768 | `checkpoint_teacher.pth`, `checkpoint_student.pth` (GitHub `bytedance/ibot`) | Apache 2.0 |
| `siglip2_b16` | SigLIP 2 B/16, 512 px | 768 | `model.safetensors` (Hugging Face `google/siglip2-base-patch16-512`) | Apache 2.0 |
| `vggt_omega_enc` | the encoder of VGGT-Ω, a DINOv3 ViT-L/16 | 1024 | `vggt_omega_1b_512.pt` (Hugging Face `facebook/VGGT-Omega`), or an extract of its encoder | FAIR Noncommercial Research License |

    python train_canvas.py --backbone pe_spatial_b16 --name avit512_pe_s0 --data $SAV --weights $PE \
        --stats runs/stats_pe_spatial_b16_crop512.pt

The code reads the released weight files itself (`avit/dinov3.py`, `avit/vit.py`); it needs no other package. The canvas
follows the backbone's width. The feature loss is in each teacher's own units, so losses of different backbones are not
comparable: compare them by a task score.

**Adding a backbone.** A backbone is an entry in `REGISTRY` in `avit/backbones.py`, whose docstring lists the fields: the
width, depth and heads, the tokens before the patches, the pixel normalisation, the kind of position encoding, the patch size
(16 or 14 px) and which output is the target. A model of a family already there needs only the entry. Another plain ViT
also needs a function that maps the names in its weight file onto the model in `avit/vit.py`, as `from_pe`, `from_dinov2` and
the others there do. After adding one, check that the teacher gives the same features as the model's official implementation
on the same images.

**Another teacher or another target.** The method does not need the encoder and the teacher to be the same model, or the
target to be a feature map: the target could be another model's features, or a task's output such as depth. The code
assumes they are the same model, so the target is as wide as the encoder's tokens. A different target needs a `Teacher`
(`avit/teacher.py`) that returns one vector per 16 px patch, its statistics (`fit_stats.py`), and the read-out and the map
from targets into cells (`head` and `dmap` in `avit/canvas.py`) sized for its width. We have not tried this.

**The encoder of a larger model.** `--backbone vggt_omega_enc` trains aViT from the encoder inside VGGT-Ω, the paper's aViT-L.
`--weights` is VGGT-Ω's released checkpoint, or the encoder alone, which `python -m avit.vggt_omega OUT.pt --src
vggt_omega_1b_512.pt` writes (1.2 GB in place of 4.6 GB). The paper trains it on SA-V, DL3DV and EgoExo4D; this repository
prepares SA-V only.

**Adapting the model that reads the features.** A model trained on the backbone's exact features (in the paper, the
aggregator of VGGT-Ω) can be adapted to the canvas's read-out in a second stage: freeze the trained aViT, add LoRA to the
downstream model's linear layers, and train only the LoRA to reproduce the original pipeline's outputs on the same frames.
The paper uses rank 16. That stage depends on the downstream model's code and is not in this repository.

## Several fixations in one glimpse

A glimpse can be built from several fixations in one pass (`avit/tokensets.py`). `case=` chooses how they are combined:

| Case | |
|---|---|
| `separate` | every fixation's own pattern, the patterns overlapping |
| `tile64`, `tile128` | one tiling of the scene: each pixel gets the smallest box any fixation gives it, and no boxes overlap |
| `dropped` | as `separate`, without the boxes that finer boxes of other fixations already cover |

```python
import numpy as np

fx = np.random.randint(0, 512, (1, 4, 3, 2))                  # 1 scene, 4 glimpses, 3 fixations a glimpse, (x, y) px
out = model.run(scene, fx, case="tile64", return_boxes=True)  # out["boxes"]: the boxes of each glimpse
```

A model trained on single fixations already accepts such glimpses. Fine-tuning on them improves it further:

    python train_canvas.py --name avit512_tilelv15k_s0 --data $SAV --weights $DV3 --stats runs/stats_dinov3_vitb16_crop512.pt \
        --finetune-from runs/avit512_s0/last.pt --tile --tile-levels 0.4,0.2,0.2,0.1,0.1 --batch 16 --steps 15000

## A CLS output

The model predicts patch features. With `--cls-out`, a small read-out beside it also predicts the teacher's CLS token of the
whole scene after every glimpse (DINOv3 backbones). `Model.run` then returns `out["cls"]`. The paper's classification
model is trained with

    python train_canvas.py --cls-out glimpse --cls-acc --cls-grad --steps 20000 --batch 8 ...

## Evaluating and exporting

    python evaluate.py --ckpt runs/avit512_s0/best.pt --stats runs/stats_dinov3_vitb16_crop512.pt --data $SAV --weights $DV3
    python export.py --ckpt runs/avit512_s0/best.pt --stats runs/stats_dinov3_vitb16_crop512.pt --out avit512.pt

`evaluate.py` prints the held-out feature losses after 1, 2, 4 and 8 glimpses on still scenes and on clips. `export.py`
writes one inference file without the optimiser's state.

## The benchmark

`benchmark/` scores a model on video object segmentation (DAVIS, YouTube-VOS, MOSE), semantic segmentation (ADE20K), depth
(NYUv2), correspondence and other tasks; the segmentation and depth heads are trained on the model's own canvas. Its `README.md` describes the system
and `SUBMISSION.md` the folder a model is handed over in. `make_bench_folder.py` makes that folder from a checkpoint:

    python make_bench_folder.py --ckpt runs/avit512_s0/last.pt --stats runs/stats_dinov3_vitb16_crop512.pt --out FOLDER

## Files

| | |
|---|---|
| `avit/inference.py` | `avit.load` and `Model.run` |
| `avit/fovea.py` | the foveation pattern, the tokens of a glimpse, the zoom |
| `avit/encoder.py` | the foveated encoder |
| `avit/canvas.py` | the canvas model: read, token block, write, rescale, read-out |
| `avit/teacher.py` | the teacher on the whole scene, the standardisation |
| `avit/backbones.py`, `dinov3.py`, `vit.py`, `vggt_omega.py` | the backbones |
| `avit/tokensets.py` | glimpses of several fixations |
| `avit/data.py`, `validate.py` | the training data and the held-out losses |
| `train_canvas.py`, `slurm/train.sbatch` | the trainer, and a Slurm job for it |
| `prepare_sav.py`, `fit_stats.py` | the training data from SA-V's tars; the target's statistics |
| `evaluate.py`, `export.py` | the held-out losses; an inference file |
| `make_bench_folder.py`, `benchmark/` | a model's folder for the benchmark; the benchmark |

## Citation

```bibtex
@article{fry2026active,
  title={Active Vision Transformers},
  author={Fry, Nicholas and Kim, Shinjeong and Lewandowski, Maciej and Taher, Marwan and Dudek, Piotr and Kelly, Paul H. J. and Davison, Andrew J.},
  journal={arXiv preprint arXiv:XXXX.XXXXX},
  year={2026}
}
```

## Licence

To be decided. `NOTICE.md` lists the code and weights of others that this repository uses or reads, with their licences.
