## Headline (512 px scene; ours = every3_loop_512 at 1 pass a glimpse)

### Overall

| method | GFLOPs | decoders | n | IoU | AbsRel | RMSE (m) | delta1 | AbsRel, med. | RMSE, med. | delta1, med. |
|---|---|---|---|---|---|---|---|---|---|---|
| Ours, 512 px (every3_loop_512, 1 pass a glimpse), 1 glimpse at the COM | 19.7 | 9.5 | 5507 | 0.611 ± 0.003 | 0.164 ± 0.002 | 0.505 | 0.782 ± 0.004 | 0.049 | 0.198 | 0.970 |
| Ours, 512 px (1 pass), 1 glimpse at the COM; teaser's mask head (never trained on NYUv2) | 19.7 | 5.1 | 5507 | 0.419 ± 0.003 |  |  |  |  |  |  |
| DINOv3-B, whole scene, 512 px; teaser's mask head (never trained on NYUv2) | 215.0 | 5.1 | 5507 | 0.451 ± 0.004 |  |  |  |  |  |  |
| CanViT-B, 1 full view (512 px scene as one glimpse) | 17.1 | 9.5 | 5507 | 0.565 ± 0.003 | 0.170 ± 0.002 | 0.528 | 0.761 ± 0.005 | 0.052 | 0.212 | 0.965 |
| CanViT-B, 1 glimpse of 128 px at the COM | 17.1 | 9.5 | 5507 | 0.562 ± 0.003 | 0.281 ± 0.003 | 0.837 | 0.527 ± 0.006 | 0.063 | 0.252 | 0.951 |
| CanViT-B, 1 glimpse of 256 px at the COM | 17.1 | 9.5 | 5507 | 0.618 ± 0.003 | 0.190 ± 0.002 | 0.576 | 0.711 ± 0.005 | 0.052 | 0.211 | 0.967 |
| CanViT-B, 2 glimpses: full view, then 128 px at the COM (extra) | 32.6 | 9.5 | 5507 | 0.625 ± 0.003 | 0.144 ± 0.002 | 0.458 | 0.812 ± 0.004 | 0.049 | 0.201 | 0.970 |
| DINOv3-B, whole scene, 512 px (reference) | 215.0 | 9.5 | 5507 | 0.677 ± 0.003 | 0.107 ± 0.001 | 0.353 | 0.895 ± 0.003 | 0.040 | 0.168 | 0.980 |
| STT-B, fixation at the COM, 512 px scene | 20.3 |  | 5507 | 0.605 ± 0.004 |  |  |  |  |  |  |
| STT-B, fixation at the COM, 720 px scene | 20.3 |  | 5507 | 0.600 ± 0.004 |  |  |  |  |  |  |
| STT-B, fixation at the COM, 1280 px scene | 20.3 |  | 5507 | 0.571 ± 0.004 |  |  |  |  |  |  |
| SAM ViT-H, point at the COM (1024 px) | 5964.7 |  | 5507 | 0.616 ± 0.004 |  |  |  |  |  |  |
| SAM 2.1 Hiera-tiny, point at the COM (1024 px) | 296.0 |  | 5507 | 0.622 ± 0.004 |  |  |  |  |  |  |

### By object size (share of the 480 px square)

| method | IoU S | IoU M | IoU L | AbsRel S | AbsRel M | AbsRel L | RMSE S | RMSE M | RMSE L | delta1 S | delta1 M | delta1 L |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Ours 512 | 0.569 | 0.642 | 0.685 | 0.163 | 0.168 | 0.155 | 0.532 | 0.512 | 0.400 | 0.780 | 0.772 | 0.808 |
| Ours 512, teaser head | 0.421 | 0.406 | 0.441 |  |  |  |  |  |  |  |  |  |
| DINOv3-B 512 px, teaser head | 0.456 | 0.444 | 0.450 |  |  |  |  |  |  |  |  |  |
| CanViT-B full view | 0.479 | 0.637 | 0.695 | 0.177 | 0.172 | 0.145 | 0.572 | 0.528 | 0.382 | 0.746 | 0.760 | 0.813 |
| CanViT-B COM 128 px | 0.605 | 0.576 | 0.394 | 0.276 | 0.275 | 0.310 | 0.843 | 0.838 | 0.818 | 0.551 | 0.525 | 0.449 |
| CanViT-B COM 256 px | 0.578 | 0.674 | 0.630 | 0.190 | 0.191 | 0.190 | 0.597 | 0.582 | 0.496 | 0.717 | 0.704 | 0.710 |
| CanViT-B full + COM 128 | 0.583 | 0.663 | 0.685 | 0.144 | 0.148 | 0.135 | 0.481 | 0.468 | 0.360 | 0.811 | 0.802 | 0.835 |
| DINOv3-B 512 px | 0.640 | 0.713 | 0.720 | 0.107 | 0.108 | 0.101 | 0.377 | 0.355 | 0.271 | 0.894 | 0.892 | 0.906 |
| STT-B 512 px | 0.615 | 0.615 | 0.551 |  |  |  |  |  |  |  |  |  |
| STT-B 720 px | 0.625 | 0.595 | 0.525 |  |  |  |  |  |  |  |  |  |
| STT-B 1280 px | 0.599 | 0.557 | 0.509 |  |  |  |  |  |  |  |  |  |
| SAM ViT-H | 0.629 | 0.616 | 0.576 |  |  |  |  |  |  |  |  |  |
| SAM 2.1 tiny | 0.639 | 0.630 | 0.550 |  |  |  |  |  |  |  |  |  |

### COM outside the mask, and inside

| method | IoU, outside | IoU, inside | AbsRel, outside | AbsRel, inside | RMSE, outside | delta1, outside | delta1, inside |
|---|---|---|---|---|---|---|---|
| Ours 512 | 0.230 | 0.640 | 0.164 | 0.163 | 0.543 | 0.782 | 0.782 |
| Ours 512, teaser head | 0.162 | 0.438 |  |  |  |  |  |
| DINOv3-B 512 px, teaser head | 0.158 | 0.473 |  |  |  |  |  |
| CanViT-B full view | 0.241 | 0.589 | 0.172 | 0.170 | 0.573 | 0.742 | 0.763 |
| CanViT-B COM 128 px | 0.187 | 0.591 | 0.279 | 0.281 | 0.875 | 0.528 | 0.527 |
| CanViT-B COM 256 px | 0.237 | 0.647 | 0.186 | 0.191 | 0.607 | 0.707 | 0.712 |
| CanViT-B full + COM 128 | 0.228 | 0.655 | 0.146 | 0.144 | 0.499 | 0.797 | 0.813 |
| DINOv3-B 512 px | 0.223 | 0.711 | 0.110 | 0.107 | 0.386 | 0.894 | 0.895 |
| STT-B 512 px | 0.169 | 0.638 |  |  |  |  |  |
| STT-B 720 px | 0.154 | 0.633 |  |  |  |  |  |
| STT-B 1280 px | 0.124 | 0.605 |  |  |  |  |  |
| SAM ViT-H | 0.154 | 0.651 |  |  |  |  |  |
| SAM 2.1 tiny | 0.137 | 0.659 |  |  |  |  |  |

### Paired differences (same objects)

| pair (a - b) | n | IoU a - b | share a better (IoU) | AbsRel a - b | share a better (AbsRel) |
|---|---|---|---|---|---|
| ours512 - canvit128 | 5507 | +0.049 ± 0.003 | 0.55 | -0.117 ± 0.003 | 0.70 |
| ours512 - canvit256 | 5507 | -0.007 ± 0.002 | 0.45 | -0.027 ± 0.002 | 0.57 |
| ours512 - canvit_full | 5507 | +0.047 ± 0.002 | 0.59 | -0.007 ± 0.002 | 0.52 |
| ours512 - canvit_full+128 | 5507 | -0.014 ± 0.002 | 0.41 | +0.019 ± 0.002 | 0.45 |
| ours512 - stt512 | 5507 | +0.006 ± 0.003 | 0.44 |  | |
| ours512_teaserhead - stt512 | 5507 | -0.186 ± 0.004 | 0.24 |  | |
| dino512_teaserhead - stt512 | 5507 | -0.154 ± 0.004 | 0.29 |  | |
| ours512_teaserhead - dino512_teaserhead | 5507 | -0.032 ± 0.002 | 0.40 |  | |
| ours512 - ours512_teaserhead | 5507 | +0.192 ± 0.003 | 0.83 |  | |
| ours512 - sam_vit_h | 5507 | -0.005 ± 0.004 | 0.39 |  | |
| ours512 - dino512 | 5507 | -0.065 ± 0.002 | 0.23 | +0.057 ± 0.002 | 0.30 |
| sam_vit_h - stt512 | 5507 | +0.011 ± 0.004 | 0.59 |  | |

Objects: 5507 (small 2824, medium 1832, large 851; COM outside the mask 387, inside 5120). S: 0.5 to 2% of the square, M: 2 to 8%, L: 8 to 40%. ± is the standard error of the mean over objects. 'med.': the prediction scaled per object by median(gt) / median(pred) inside the mask. GFLOPs: the method itself (ours: the mean over the COM glimpses); 'decoders': the shared mask and depth heads at the method's grid, counted separately.

## Ours against STT-B at 512 px, under both mask heads

The same 5,507 objects, 512 px scene, fixation pixel and IoU (logit > 0 at 480 px). 'NYUv2 head': head_mask_nyu.pt (fine-tuned on NYUv2 train objects); 'teaser head': the teaser's head_mask.pt (YouTube-VOS and SA-1B, never NYUv2). STT-B uses its own decoder in both columns.

| subset | n | STT-B | Ours, NYUv2 head | Ours - STT, NYUv2 head | Ours, teaser head | Ours - STT, teaser head | DINOv3, NYUv2 head | DINOv3, teaser head |
|---|---|---|---|---|---|---|---|---|
| all | 5507 | 0.605 | 0.611 | +0.006 ± 0.003 (0.44) | 0.419 | -0.186 ± 0.004 (0.24) | 0.677 | 0.451 |
| small | 2824 | 0.615 | 0.569 | -0.046 ± 0.004 (0.35) | 0.421 | -0.194 ± 0.005 (0.22) | 0.640 | 0.456 |
| medium | 1832 | 0.615 | 0.642 | +0.028 ± 0.005 (0.46) | 0.406 | -0.209 ± 0.007 (0.23) | 0.713 | 0.444 |
| large | 851 | 0.551 | 0.685 | +0.134 ± 0.009 (0.66) | 0.441 | -0.110 ± 0.011 (0.36) | 0.720 | 0.450 |
| COM outside | 387 | 0.169 | 0.230 | +0.060 ± 0.011 (0.66) | 0.162 | -0.007 ± 0.011 (0.58) | 0.223 | 0.158 |
| COM inside | 5120 | 0.638 | 0.640 | +0.002 ± 0.003 (0.42) | 0.438 | -0.199 ± 0.004 (0.22) | 0.711 | 0.473 |

Differences are paired over the same objects: mean ± standard error, and in brackets the share of objects where ours is better.

## Appendix (not headline): the 720 px model, its DINOv3 reference, and ours at 3 passes

### Overall

| method | GFLOPs | decoders | n | IoU | AbsRel | RMSE (m) | delta1 | AbsRel, med. | RMSE, med. | delta1, med. |
|---|---|---|---|---|---|---|---|---|---|---|
| Ours, 512 px, 3 passes a glimpse (the file's default; superseded), 1 glimpse at the COM | 26.6 | 9.5 | 5507 | 0.621 ± 0.003 | 0.161 ± 0.002 | 0.491 | 0.787 ± 0.004 | 0.047 | 0.191 | 0.972 |
| Ours, 720 px (100k steps, extra), 1 glimpse at the COM | 23.8 | 18.9 | 5507 | 0.648 ± 0.003 | 0.139 ± 0.002 | 0.436 | 0.833 ± 0.004 | 0.047 | 0.190 | 0.973 |
| Ours, 720 px (extra), 1 glimpse at the COM, zoom 2 (scene enlarged 2x) | 33.2 | 18.9 | 5507 | 0.659 ± 0.003 | 0.134 ± 0.002 | 0.423 | 0.837 ± 0.004 | 0.045 | 0.184 | 0.976 |
| Ours, 720 px (extra), 1 glimpse at the COM, zoom 0.5 (scene reduced 2x) | 14.0 | 18.9 | 5507 | 0.626 ± 0.003 | 0.157 ± 0.002 | 0.486 | 0.797 ± 0.004 | 0.049 | 0.200 | 0.971 |
| DINOv3-B, whole scene, 720 px (reference) | 499.1 | 18.9 | 5507 | 0.695 ± 0.003 | 0.107 ± 0.001 | 0.354 | 0.895 ± 0.003 | 0.040 | 0.167 | 0.980 |

### By object size (share of the 480 px square)

| method | IoU S | IoU M | IoU L | AbsRel S | AbsRel M | AbsRel L | RMSE S | RMSE M | RMSE L | delta1 S | delta1 M | delta1 L |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Ours 512, 3 passes | 0.583 | 0.648 | 0.690 | 0.161 | 0.165 | 0.153 | 0.518 | 0.496 | 0.389 | 0.786 | 0.778 | 0.813 |
| Ours 720 (extra) | 0.622 | 0.666 | 0.696 | 0.140 | 0.142 | 0.130 | 0.463 | 0.440 | 0.341 | 0.833 | 0.822 | 0.856 |
| Ours 720, zoom 2 | 0.632 | 0.683 | 0.699 | 0.133 | 0.138 | 0.127 | 0.443 | 0.432 | 0.338 | 0.844 | 0.819 | 0.853 |
| Ours 720, zoom 0.5 | 0.596 | 0.650 | 0.675 | 0.157 | 0.159 | 0.150 | 0.512 | 0.488 | 0.396 | 0.796 | 0.790 | 0.813 |
| DINOv3-B 720 px | 0.669 | 0.720 | 0.725 | 0.107 | 0.109 | 0.102 | 0.377 | 0.357 | 0.275 | 0.896 | 0.891 | 0.903 |

### COM outside the mask, and inside

| method | IoU, outside | IoU, inside | AbsRel, outside | AbsRel, inside | RMSE, outside | delta1, outside | delta1, inside |
|---|---|---|---|---|---|---|---|
| Ours 512, 3 passes | 0.229 | 0.651 | 0.160 | 0.161 | 0.524 | 0.788 | 0.787 |
| Ours 720 (extra) | 0.206 | 0.682 | 0.149 | 0.139 | 0.495 | 0.817 | 0.834 |
| Ours 720, zoom 2 | 0.204 | 0.693 | 0.137 | 0.134 | 0.461 | 0.847 | 0.836 |
| Ours 720, zoom 0.5 | 0.210 | 0.658 | 0.164 | 0.156 | 0.548 | 0.777 | 0.798 |
| DINOv3-B 720 px | 0.210 | 0.732 | 0.110 | 0.107 | 0.387 | 0.897 | 0.895 |

### Paired differences (same objects)

| pair (a - b) | n | IoU a - b | share a better (IoU) | AbsRel a - b | share a better (AbsRel) |
|---|---|---|---|---|---|
| ours512_p3 - ours512 | 5507 | +0.010 ± 0.001 | 0.61 | -0.002 ± 0.000 | 0.57 |
| ours720 - ours512 | 5507 | +0.037 ± 0.002 | 0.66 | -0.024 ± 0.001 | 0.61 |
| ours720 - dino720 | 5507 | -0.047 ± 0.001 | 0.24 | +0.032 ± 0.001 | 0.36 |

