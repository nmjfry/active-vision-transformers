# Baselines: CanViT-B trained the same way as aViT

The paper compares aViT with CanViT-B. For a fair comparison we also train CanViT-B ourselves, with the same data,
fixations, schedule and loss as aViT. The CanViT code is used unchanged. We train it from two starting points: the DINOv3
weights and the released CanViT-B weights. This folder contains the code to train these baselines and prepare them for the
benchmark.

| | |
|---|---|
| `train_canvit.py` | the training script |
| `make_canvit_folder.py` | prepares a trained run for the benchmark |
| `canvit_bench.py` | the entry point that the benchmark calls in the prepared folder |
| `canvit_5e13a99/` | the CanViT model code (m2b3/CanViT at commit 5e13a99), with its `LICENSE` and `NOTICE` |

## What is the same as for aViT

These are the same as in the aViT training script (`train_canvas.py`): the SA-V data (cropped to 512 px, half the steps on
still scenes and half on clips), the centre of each glimpse, the DINOv3 ViT-B/16 target and its statistics file, the loss
after every trained glimpse, and the schedule of 100,000 steps at batch size 32.

The model, the weight decay and the size of each glimpse are CanViT's own. The size is drawn from the distribution that
CanViT is trained with, because a CanViT glimpse is a window with a side length and an aViT glimpse is not. The learning
rates depend on the starting point (see the docstring of `train_canvit.py`).

## Training

    python baselines/train_canvit.py --name canvit512_dv3_s0 --init dv3 --data $SAV --weights $DV3 \
        --stats runs/stats_dinov3_vitb16_crop512.pt

    python baselines/train_canvit.py --name canvit512_rel_s0 --init released --released $CANVIT/model.safetensors \
        --data $SAV --weights $DV3 --stats runs/stats_dinov3_vitb16_crop512.pt

Here `$SAV` is the prepared SA-V folder (`prepare_sav.py`) and `$DV3` is the folder with the DINOv3 ViT-B/16 weights, as for
aViT.

- `--init dv3` starts the CanViT-B backbone from DINOv3 ViT-B/16 and the rest of the model from new weights.
- `--init released` fine-tunes the released CanViT-B, which the benchmark calls
  `canvit/canvitb16-add-vpe-pretrain-g128px-s512px-in21k-dv3b16-2026-02-02` on the Hugging Face Hub. `$CANVIT` is the folder
  with its `model.safetensors`.

Use the same statistics file as for an aViT run. It is created on the first run if it does not exist. A run is saved to
`runs/<name>/` with `args.json`, `metrics.jsonl`, `best.pt`, `last.pt` and `DONE`. To resume a run, run the same command
again. The docstring of `train_canvit.py` describes every option.

## Preparing a run for the benchmark

    python baselines/make_canvit_folder.py --ckpt runs/canvit512_dv3_s0/last.pt \
        --stats runs/stats_dinov3_vitb16_crop512.pt --out FOLDER

This writes the model, the entry point, a copy of the CanViT code and the model record. It then loads the folder in a new
process, as the benchmark does, and checks the outputs. The released CanViT-B is already in the benchmark
(`benchmark/reference/canvit_b_released`).

## Licences

`canvit_5e13a99/` contains code copied from https://github.com/m2b3/CanViT under the MIT licence (`canvit_5e13a99/LICENSE`).
Its `NOTICE` lists the files, including the three that differ from the original: two trimmed `__init__` files and a stand-in
for the Hub loading. The released CanViT-B weights belong to CanViT, and the DINOv3 weights are under Meta's DINOv3 License.
Neither is included in this repository. The other three files in this folder are ours.
