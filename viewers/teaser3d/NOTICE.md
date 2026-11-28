# Third-party code, weights and data used by the viewer

Only the CanViT code is included in this folder. Download the weights and the clips separately (see the table in the
README). They keep their own licences.

## DINOv3 (weights not in git, DINOv3 License)

Put DINOv3 ViT-B/16 (`facebook/dinov3-vitb16-pretrain-lvd1689m`), by Meta, in `assets/dinov3_vitb16/`. It is released under
the DINOv3 License. The licence text comes with the weights (`LICENSE.md`). You may pass the weights on only under the terms
of that agreement and with a copy of it, and using them means that you accept it. Research that uses them must acknowledge
DINOv3.

The aViT models (`models/`), the CanViT-B checkpoint (`assets/canvit/`) and the decoders (`head_*.pt`) were trained with
DINOv3 as the teacher, and the aViT models start from the DINOv3 weights. The DINOv3 License applies to them as well.

`avit/dinov3.py` is a PyTorch implementation of the DINOv3 ViT. It follows the module layout of `DINOv3ViTModel` in Hugging
Face transformers, so that it can load the released `model.safetensors`.

## Depth Anything V2 Small (weights not in git, Apache 2.0)

Put `depth-anything/Depth-Anything-V2-Small-hf` (L. Yang et al., "Depth Anything V2", NeurIPS 2024) in
`assets/depth_anything_v2_small/`. It is released under the Apache License 2.0. The viewer uses it as the reference for the
depth error, and the depth decoder was trained to match it.

## Marigold (weights not in git, OpenRAIL++; only for `marigold_depth.py`)

Put `prs-eth/marigold-depth-v1-1` (B. Ke et al., "Repurposing Diffusion-Based Image Generators for Monocular Depth
Estimation", CVPR 2024) in `assets/marigold_depth_v1_1/`. It is released under the OpenRAIL++ licence named in its model
card. `marigold_depth.py` runs it through Hugging Face diffusers (Apache 2.0, installed separately) as a third depth
reference for the viewer. The maps that it writes (`marigold/`) are not in git.

## CanViT (code in this folder, MIT; weights not in git)

`canvit/canvit_5e13a99/` contains the CanViT model code from https://github.com/m2b3/CanViT at commit 5e13a99, under the MIT
licence (see its `LICENSE`). Its `NOTICE` lists the files. `avit/rope.py` (`make_rope_periods`, `compute_2d_rope`,
`apply_2d_rope`) is copied from the same project under the same licence, and the canvas read and write follow CanViT's
canvas attention.

`assets/canvit/canvit_released_sav.pt` is the released CanViT-B weights after fine-tuning on SA-V for 100,000 steps (the
weights and the step only).

## Segment This Thing's foveation pattern (no code included)

`avit/fovea.py` writes out the foveation pattern of Segment This Thing (Schmidt and Newcombe, "Segment This Thing: Foveated
Tokenization for Efficient Point-Prompted Segmentation", CVPR 2025). The STT code is not used.

## DAVIS 2017 (clips not in git, CC BY-NC 4.0)

Put the 18 clips of DAVIS 2017 that the page lists in `assets/davis/`, at full resolution with their annotations. They are
from J. Pont-Tuset et al., "The 2017 DAVIS Challenge on Video Object Segmentation" (2017), released under Creative Commons
Attribution-NonCommercial 4.0. They may not be used commercially. The original sources of the videos are listed in
SOURCES.md of the dataset.

## Training data (not in git)

The aViT and CanViT-B models were trained on frames of SA-V (Meta, released with SAM 2). The decoders were trained on one
frame of each YouTube-VOS 2019 training video and on 1,000 SA-1B images. None of these data are in the repository.

## Loaded by the page from the internet

three.js 0.160 (MIT) from cdn.jsdelivr.net, and the IBM Plex fonts (SIL Open Font License) from Google Fonts.
