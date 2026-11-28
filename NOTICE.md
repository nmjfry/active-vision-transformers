# Third-party code, weights and data

## CanViT's rotary position encoding (code, MIT)

`avit/rope.py` (`make_rope_periods`, `compute_2d_rope`, `apply_2d_rope`) is copied from CanViT-PyTorch,
https://github.com/m2b3/CanViT, under this licence:

    MIT License

    Copyright (c) 2026 Yohaï-Eliel Berreby and Sabrina Du

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

The canvas read and write follow CanViT's canvas attention (CanvasAttentionRead / CanvasAttentionWrite).

## DINOv3 (weights not included)

`avit/dinov3.py` is a PyTorch implementation of DINOv3's ViT that follows the module layout of Hugging Face
transformers' `DINOv3ViTModel`, so that it loads the released `model.safetensors`. DINOv3's weights are under Meta's DINOv3
License and are not in this repository: download `facebook/dinov3-vitb16-pretrain-lvd1689m` after accepting the licence.
A model trained from DINOv3 starts from its weights (the teacher and the encoder), so the DINOv3 License applies to its
checkpoints as well.

## Other backbones (weights not included)

`avit/vit.py` implements Perception Encoder (PE-Spatial), SigLIP 2, C-RADIOv3, DINOv2 and iBOT in PyTorch, written
from their official code (facebookresearch/perception_models, Apache 2.0; Hugging Face transformers' SigLIP, Apache 2.0; the code
in the nvidia/C-RADIOv3-B repository; facebookresearch/dinov2, Apache 2.0; bytedance/ibot, Apache 2.0); no code is copied. Their
weights are not in this repository: PE-Spatial-B16-512, SigLIP 2, DINOv2 ViT-B/14 with registers
(`dinov2_vitb14_reg4_pretrain.pth`) and iBOT ViT-B/16 (bytedance/ibot's release) are under Apache 2.0, C-RADIOv3-B under the NVIDIA Open Model License, and DINOv3 ViT-S/16, ViT-L/16 and ViT-H+/16 under the
DINOv3 License (each repository asks the user to accept it). A run on one of them starts from its weights, so their licence
applies to its checkpoints. The list, with links: README, "Other backbones".

`avit/vggt_omega.py` maps the weights of VGGT-Omega's encoder (facebook/VGGT-Omega on Hugging Face, gated) onto
`avit/dinov3.py`'s model. They are under the FAIR Noncommercial Research License, and so is a model trained from them.

## Segment This Thing's foveation pattern (no code included)

`avit/fovea.py` writes out the foveation pattern of Segment This Thing (Schmidt and Newcombe, "Segment This
Thing: Foveated Tokenization for Efficient Point-Prompted Segmentation", CVPR 2025): 172 tokens of 16 x 16 px at strides 1,
2, 4, 6 and 8. STT's code is not used; the pattern was checked to give the same tokens as STT's `Foveator`.

## SA-V (data not included)

The models are trained on frames of SA-V's training videos (Meta, released with SAM 2 under CC BY 4.0). The frames are not in
this repository; `prepare_sav.py` makes them from the downloaded tars.

## The benchmark

`benchmark/NOTICE.md` lists what the benchmark uses of others.
