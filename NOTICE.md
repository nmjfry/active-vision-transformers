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

`avit/dinov3.py` is a PyTorch implementation of the DINOv3 ViT. It follows the module layout of `DINOv3ViTModel` in Hugging
Face transformers, so it can load the released `model.safetensors`. The DINOv3 weights are under Meta's DINOv3 License and
are not included in this repository. Accept the licence and download `facebook/dinov3-vitb16-pretrain-lvd1689m`. A model
trained from DINOv3 starts from its weights (the teacher and the encoder), so the DINOv3 License also applies to its
checkpoints.

## Other backbones (weights not included)

`avit/vit.py` implements Perception Encoder (PE-Spatial), SigLIP 2, C-RADIOv3, DINOv2 and iBOT in PyTorch. It was written
from the official code, and no code is copied: facebookresearch/perception_models (Apache 2.0), the SigLIP model in Hugging
Face transformers (Apache 2.0), the code in the nvidia/C-RADIOv3-B repository, facebookresearch/dinov2 (Apache 2.0) and
bytedance/ibot (Apache 2.0).

The weights are not included in this repository. PE-Spatial-B16-512, SigLIP 2, DINOv2 ViT-B/14 with registers
(`dinov2_vitb14_reg4_pretrain.pth`) and iBOT ViT-B/16 (the bytedance/ibot release) are under Apache 2.0. C-RADIOv3-B is
under the NVIDIA Open Model License. DINOv3 ViT-S/16, ViT-L/16 and ViT-H+/16 are under the DINOv3 License, which each
repository asks you to accept. A model trained from one of these backbones starts from its weights, so the licence of the
weights also applies to its checkpoints. See README, "Other backbones", for the list.

`avit/vggt_omega.py` maps the weights of the VGGT-Omega encoder (facebook/VGGT-Omega on Hugging Face, gated) onto the model
in `avit/dinov3.py`. These weights are under the FAIR Noncommercial Research License, and so is any model trained from them.

## Segment This Thing's foveation pattern (no code included)

`avit/fovea.py` implements the foveation pattern of Segment This Thing (Schmidt and Newcombe, "Segment This Thing: Foveated
Tokenization for Efficient Point-Prompted Segmentation", CVPR 2025): 172 tokens of 16 x 16 px at strides 1, 2, 4, 6 and 8.
The STT code is not used. We checked that the pattern gives the same tokens as the `Foveator` in STT.

## SA-V (data not included)

We train the models on frames from the SA-V training videos (Meta, released with SAM 2 under CC BY 4.0). The frames are not
included in this repository. Use `prepare_sav.py` to extract them from the downloaded tars.

## The paper's material (branch `paper`)

- `baselines/canvit_5e13a99/` contains the CanViT model code from https://github.com/m2b3/CanViT at commit 5e13a99, under the
  MIT licence above (see its `LICENSE`). Its `NOTICE` lists the files. `viewers/teaser3d/canvit/` contains the same code, as
  used by the viewer.
- `figures/code/common/fonts/` contains TeX Gyre Termes (B. Jackowski and J. M. Nowacki, for the TeX users groups), the font
  used in the graphs, under the GUST Font License included with it. `figures/code/rodin_teaser_small/fonts/` contains IBM
  Plex Sans under the SIL Open Font License included with it.
- In `figures/code/common/cmaps/`, `thermal.txt` is the thermal colour map from cmocean (MIT, `LICENSE_cmocean.txt`).
  `lipari.txt`, `batlow.txt` and `navia.txt` are from Fabio Crameri's Scientific colour maps (MIT, `LICENSE.txt`). The other
  files contain colours only.
- The figures show third-party images: frames from DAVIS 2017 (J. Pont-Tuset et al., CC BY-NC 4.0) in the video comparison,
  and images from NYU Depth v2 (N. Silberman et al.) in the multi-fovea comparison.
- `viewers/` has its own notices. See `viewers/teaser3d/NOTICE.md` and the licence next to three.js in
  `viewers/teaser_live/vendor/three/`.

## The benchmark

See `benchmark/NOTICE.md` for the third-party material that the benchmark uses.
