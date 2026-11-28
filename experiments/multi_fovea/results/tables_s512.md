
**STT-B, 512 px scene**

| condition | n | tokens | GFLOPs | IoU | change from own single | better / worse |
|---|---|---|---|---|---|---|
| STT-B, single (unmodified path) | 1 | 172 | 31.2 | 0.605 ± 0.004 | reference |  |
| STT-B, single (new path) | 1 | 79 | 14.1 | 0.605 ± 0.004 | +0.000 ± 0.000 (0.000) | 0.20 / 0.19 |
| STT-B, independent, highest predicted IoU | 2 | 157 | 28.1 | 0.612 ± 0.004 | +0.007 ± 0.002 (0.002) | 0.32 / 0.31 |
| STT-B, independent, highest predicted IoU | 4 | 313 | 56.0 | 0.611 ± 0.004 | +0.006 ± 0.002 (0.002) | 0.39 / 0.39 |
| STT-B, independent, union | 2 | 157 | 28.1 | 0.624 ± 0.004 | +0.019 ± 0.002 (0.002) | 0.56 / 0.43 |
| STT-B, independent, union | 4 | 313 | 56.0 | 0.612 ± 0.004 | +0.007 ± 0.003 (0.003) | 0.47 / 0.53 |
| STT-B, joint, separate | 2 | 157 | 28.4 | 0.573 ± 0.004 | -0.032 ± 0.003 (0.003) | 0.40 / 0.60 |
| STT-B, joint, separate | 4 | 313 | 58.1 | 0.504 ± 0.004 | -0.101 ± 0.003 (0.004) | 0.31 / 0.69 |
| STT-B, joint, dropped | 2 | 153 | 27.7 | 0.574 ± 0.004 | -0.031 ± 0.003 (0.003) | 0.40 / 0.60 |
| STT-B, joint, dropped | 4 | 295 | 54.7 | 0.519 ± 0.004 | -0.086 ± 0.003 (0.004) | 0.32 / 0.68 |
| STT-B, joint, tile64 | 1 | 115 | 20.7 | 0.542 ± 0.004 | -0.063 ± 0.003 (0.003) | 0.31 / 0.69 |
| STT-B, joint, tile64 | 2 | 132 | 23.8 | 0.510 ± 0.004 | -0.095 ± 0.003 (0.004) | 0.29 / 0.71 |
| STT-B, joint, tile64 | 4 | 155 | 28.0 | 0.474 ± 0.003 | -0.131 ± 0.004 (0.004) | 0.25 / 0.75 |
| STT-B, joint, tile128 | 1 | 99 | 17.7 | 0.547 ± 0.004 | -0.058 ± 0.003 (0.003) | 0.31 / 0.69 |
| STT-B, joint, tile128 | 2 | 117 | 21.1 | 0.514 ± 0.004 | -0.091 ± 0.003 (0.004) | 0.29 / 0.71 |
| STT-B, joint, tile128 | 4 | 142 | 25.6 | 0.479 ± 0.003 | -0.126 ± 0.004 (0.004) | 0.25 / 0.75 |

**STT-B, 512 px scene: alternatives and diagnostics**

| condition | n | tokens | GFLOPs | IoU | change from own single | better / worse |
|---|---|---|---|---|---|---|
| STT-B, independent, oracle pick (diagnostic) | 2 | 157 | 28.1 | 0.669 ± 0.003 | +0.064 ± 0.002 (0.002) | 0.57 / 0.10 |
| STT-B, independent, oracle pick (diagnostic) | 4 | 313 | 56.0 | 0.710 ± 0.003 | +0.105 ± 0.002 (0.002) | 0.78 / 0.05 |
| STT-B, one fovea alone at fixation 2 (a mask pixel) | 1 | 78 | 14.0 | 0.589 ± 0.004 | -0.016 ± 0.003 (0.003) | 0.47 / 0.53 |
| STT-B, one fovea alone at fixation 3 (a mask pixel) | 1 | 78 | 13.9 | 0.586 ± 0.004 | -0.019 ± 0.003 (0.003) | 0.47 / 0.53 |
| STT-B, one fovea alone at fixation 4 (a mask pixel) | 1 | 78 | 14.0 | 0.587 ± 0.004 | -0.018 ± 0.003 (0.003) | 0.46 / 0.54 |
| STT-B, joint, separate, overlaps by the mean | 2 | 157 | 28.4 | 0.559 ± 0.004 | -0.046 ± 0.003 (0.003) | 0.41 / 0.59 |
| STT-B, joint, separate, overlaps by the mean | 4 | 313 | 58.1 | 0.462 ± 0.004 | -0.143 ± 0.004 (0.004) | 0.30 / 0.69 |
| STT-B, joint, dropped, overlaps by the mean | 2 | 153 | 27.7 | 0.566 ± 0.004 | -0.039 ± 0.003 (0.003) | 0.42 / 0.58 |
| STT-B, joint, dropped, overlaps by the mean | 4 | 295 | 54.7 | 0.510 ± 0.004 | -0.095 ± 0.004 (0.004) | 0.36 / 0.64 |
| STT-B, joint, separate, the first fovea's tokens alone (diagnostic) | 2 | 157 | 28.4 | 0.549 ± 0.004 | -0.056 ± 0.003 (0.003) | 0.33 / 0.66 |
| STT-B, joint, separate, the first fovea's tokens alone (diagnostic) | 4 | 313 | 58.1 | 0.476 ± 0.004 | -0.129 ± 0.003 (0.004) | 0.27 / 0.73 |
| STT-B, joint, tile64, nearest slot of any side | 1 | 115 | 20.7 | 0.569 ± 0.004 | -0.035 ± 0.003 (0.003) | 0.34 / 0.65 |
| STT-B, joint, tile64, nearest slot of any side | 2 | 132 | 23.8 | 0.537 ± 0.004 | -0.068 ± 0.003 (0.003) | 0.32 / 0.68 |
| STT-B, joint, tile64, nearest slot of any side | 4 | 155 | 28.0 | 0.504 ± 0.003 | -0.101 ± 0.004 (0.004) | 0.28 / 0.72 |
| STT-B, joint, tile128, nearest slot of any side | 1 | 99 | 17.7 | 0.568 ± 0.004 | -0.037 ± 0.003 (0.003) | 0.34 / 0.65 |
| STT-B, joint, tile128, nearest slot of any side | 2 | 117 | 21.1 | 0.534 ± 0.004 | -0.070 ± 0.003 (0.003) | 0.31 / 0.69 |
| STT-B, joint, tile128, nearest slot of any side | 4 | 142 | 25.6 | 0.499 ± 0.003 | -0.106 ± 0.004 (0.004) | 0.28 / 0.72 |

**ours512, 512 px scene**

| condition | n | tokens | GFLOPs | IoU | change from own single | better / worse |
|---|---|---|---|---|---|---|
| ours512, single | 1 | 79 | 19.7 | 0.611 ± 0.003 | reference |  |
| ours512, sequential | 2 | 157 | 37.5 | 0.629 ± 0.003 | +0.018 ± 0.001 (0.001) | 0.65 / 0.35 |
| ours512, sequential | 4 | 313 | 73.2 | 0.640 ± 0.003 | +0.029 ± 0.001 (0.001) | 0.69 / 0.31 |
| ours512, joint, separate | 2 | 157 | 37.2 | 0.619 ± 0.003 | +0.008 ± 0.001 (0.001) | 0.56 / 0.43 |
| ours512, joint, separate | 4 | 313 | 73.8 | 0.622 ± 0.003 | +0.011 ± 0.001 (0.002) | 0.57 / 0.42 |
| ours512, joint, dropped | 2 | 153 | 36.4 | 0.619 ± 0.003 | +0.007 ± 0.001 (0.001) | 0.56 / 0.44 |
| ours512, joint, dropped | 4 | 295 | 69.6 | 0.621 ± 0.003 | +0.010 ± 0.001 (0.002) | 0.57 / 0.43 |
| ours512, joint, tile64 | 1 | 115 | 27.7 | 0.621 ± 0.003 | +0.010 ± 0.001 (0.001) | 0.57 / 0.43 |
| ours512, joint, tile64 | 2 | 132 | 31.6 | 0.624 ± 0.003 | +0.013 ± 0.001 (0.001) | 0.59 / 0.41 |
| ours512, joint, tile64 | 4 | 155 | 36.8 | 0.626 ± 0.003 | +0.015 ± 0.001 (0.001) | 0.60 / 0.40 |
| ours512, joint, tile128 | 1 | 99 | 24.1 | 0.620 ± 0.003 | +0.008 ± 0.001 (0.001) | 0.56 / 0.44 |
| ours512, joint, tile128 | 2 | 117 | 28.3 | 0.623 ± 0.003 | +0.011 ± 0.001 (0.001) | 0.58 / 0.42 |
| ours512, joint, tile128 | 4 | 142 | 33.8 | 0.626 ± 0.003 | +0.014 ± 0.001 (0.001) | 0.60 / 0.40 |
| ours512, sequential, COM last (alternative) | 2 | 157 | 37.5 | 0.630 ± 0.003 | +0.019 ± 0.001 (0.001) | 0.68 / 0.32 |
| ours512, sequential, COM last (alternative) | 4 | 313 | 73.2 | 0.641 ± 0.003 | +0.029 ± 0.001 (0.001) | 0.71 / 0.29 |
| ours512, single through the per-token path (check) | 1 | 79 | 19.7 | 0.611 ± 0.003 | +0.000 ± 0.000 (0.000) | 0.00 / 0.00 |

**STT-B: how well the pattern's slots stand for the boxes of each token set**

| token set | n | slot rule | tokens | mean distance, box centre to slot centre (px) | boxes whose side differs from the slot's | boxes whose position embedding another box has too |
|---|---|---|---|---|---|---|
| single | 1 | own slot | 79 | 0.0 | 0.00 | 0.00 |
| separate | 2 | own slot | 157 | 0.0 | 0.00 | 0.95 |
| separate | 4 | own slot | 313 | 0.0 | 0.00 | 0.98 |
| dropped | 2 | own slot | 153 | 0.0 | 0.00 | 0.95 |
| dropped | 4 | own slot | 295 | 0.0 | 0.00 | 0.99 |
| tile64 | 1 | nearest slot of the box's side | 115 | 58.2 | 0.00 | 0.83 |
| tile64 | 1 | nearest slot of any side | 115 | 22.6 | 0.51 | 0.68 |
| tile64 | 2 | nearest slot of the box's side | 132 | 50.0 | 0.00 | 0.89 |
| tile64 | 2 | nearest slot of any side | 132 | 20.6 | 0.47 | 0.79 |
| tile64 | 4 | nearest slot of the box's side | 155 | 42.5 | 0.00 | 0.92 |
| tile64 | 4 | nearest slot of any side | 155 | 18.6 | 0.43 | 0.85 |
| tile128 | 1 | nearest slot of the box's side | 99 | 35.9 | 0.00 | 0.74 |
| tile128 | 1 | nearest slot of any side | 99 | 20.2 | 0.42 | 0.59 |
| tile128 | 2 | nearest slot of the box's side | 117 | 32.1 | 0.00 | 0.83 |
| tile128 | 2 | nearest slot of any side | 117 | 18.4 | 0.39 | 0.74 |
| tile128 | 4 | nearest slot of the box's side | 142 | 28.7 | 0.00 | 0.87 |
| tile128 | 4 | nearest slot of any side | 142 | 16.8 | 0.37 | 0.82 |

**Change from own single by subset (mean paired difference in IoU)**

| condition | n | all (5507) | com_inside (5120) | com_outside (387) | small (2824) | medium (1832) | large (851) |
|---|---|---|---|---|---|---|---|
| stt_ref (IoU) | 1 | 0.605 | 0.638 | 0.169 | 0.615 | 0.615 | 0.551 |
| stt_indep_best | 2 | +0.007 | +0.001 | +0.095 | -0.003 | +0.014 | +0.027 |
| stt_indep_best | 4 | +0.006 | -0.003 | +0.120 | -0.006 | +0.012 | +0.033 |
| stt_indep_union | 2 | +0.019 | +0.010 | +0.140 | -0.016 | +0.038 | +0.098 |
| stt_indep_union | 4 | +0.007 | -0.007 | +0.192 | -0.058 | +0.035 | +0.165 |
| stt_joint_separate | 2 | -0.032 | -0.039 | +0.071 | -0.035 | -0.026 | -0.032 |
| stt_joint_separate | 4 | -0.101 | -0.114 | +0.081 | -0.109 | -0.094 | -0.086 |
| stt_joint_dropped | 2 | -0.031 | -0.039 | +0.069 | -0.035 | -0.026 | -0.029 |
| stt_joint_dropped | 4 | -0.086 | -0.099 | +0.089 | -0.102 | -0.073 | -0.060 |
| stt_joint_tile64 | 1 | -0.063 | -0.067 | -0.001 | -0.087 | -0.045 | -0.020 |
| stt_joint_tile64 | 2 | -0.095 | -0.106 | +0.051 | -0.130 | -0.076 | -0.020 |
| stt_joint_tile64 | 4 | -0.131 | -0.147 | +0.090 | -0.173 | -0.116 | -0.021 |
| stt_joint_tile128 | 1 | -0.058 | -0.063 | +0.000 | -0.083 | -0.043 | -0.008 |
| stt_joint_tile128 | 2 | -0.091 | -0.102 | +0.050 | -0.125 | -0.075 | -0.013 |
| stt_joint_tile128 | 4 | -0.126 | -0.143 | +0.096 | -0.168 | -0.114 | -0.016 |
| stt_joint_tile64_nearest | 1 | -0.035 | -0.038 | -0.001 | -0.034 | -0.048 | -0.015 |
| stt_joint_tile64_nearest | 2 | -0.068 | -0.076 | +0.046 | -0.078 | -0.068 | -0.034 |
| stt_joint_tile64_nearest | 4 | -0.101 | -0.116 | +0.098 | -0.126 | -0.086 | -0.049 |
| stt_joint_tile128_nearest | 1 | -0.037 | -0.039 | -0.003 | -0.034 | -0.050 | -0.016 |
| stt_joint_tile128_nearest | 2 | -0.070 | -0.079 | +0.046 | -0.079 | -0.074 | -0.034 |
| stt_joint_tile128_nearest | 4 | -0.106 | -0.121 | +0.093 | -0.131 | -0.091 | -0.055 |
| ours512_single (IoU) | 1 | 0.611 | 0.640 | 0.230 | 0.569 | 0.642 | 0.685 |
| ours512_seq | 2 | +0.018 | +0.019 | +0.002 | +0.020 | +0.016 | +0.013 |
| ours512_seq | 4 | +0.029 | +0.031 | +0.001 | +0.029 | +0.031 | +0.023 |
| ours512_joint_separate | 2 | +0.008 | +0.008 | +0.006 | +0.005 | +0.012 | +0.010 |
| ours512_joint_separate | 4 | +0.011 | +0.011 | +0.014 | +0.007 | +0.018 | +0.010 |
| ours512_joint_dropped | 2 | +0.007 | +0.007 | +0.005 | +0.004 | +0.011 | +0.009 |
| ours512_joint_dropped | 4 | +0.010 | +0.010 | +0.013 | +0.005 | +0.017 | +0.012 |
| ours512_joint_tile64 | 1 | +0.010 | +0.010 | +0.002 | +0.008 | +0.015 | +0.002 |
| ours512_joint_tile64 | 2 | +0.013 | +0.013 | +0.003 | +0.009 | +0.019 | +0.010 |
| ours512_joint_tile64 | 4 | +0.015 | +0.016 | +0.005 | +0.010 | +0.022 | +0.016 |
| ours512_joint_tile128 | 1 | +0.008 | +0.009 | +0.000 | +0.008 | +0.012 | +0.001 |
| ours512_joint_tile128 | 2 | +0.011 | +0.012 | +0.003 | +0.009 | +0.017 | +0.008 |
| ours512_joint_tile128 | 4 | +0.014 | +0.015 | +0.004 | +0.010 | +0.021 | +0.014 |

**Checks on every object**

```json
{
 "scene": 512,
 "objects": 5507,
 "stt": {
  "iou_unmodified_path_here": 0.6049148863925599,
  "iou_new_path_single": 0.6049150097416148,
  "iou_com_glance_stt512": 0.6049148863925599,
  "unmodified_here_vs_com_glance_max_abs_diou": 0.0,
  "objects_with_identical_mask": 3265,
  "objects_with_any_pixel_different": 2242,
  "differing_pixels_max": 85,
  "differing_pixels_mean": 1.4871981114944617,
  "differing_pixels_total_share": 6.454852914472489e-06,
  "max_abs_dlogit_max": 0.011028289794921875,
  "max_abs_dlogit_median": 0.005169868469238281,
  "new_vs_unmodified_max_abs_diou": 0.002360346184106965,
  "new_vs_unmodified_mean_abs_diou": 6.655371428878349e-05
 },
 "ours512": {
  "iou_single_slot_path": 0.6112556197432439,
  "iou_single_token_path": 0.6112556197432439,
  "token_vs_slot_path_max_abs_dfeat": 0.0,
  "token_vs_slot_path_max_abs_diou": 0.0,
  "iou_com_glance_path_here": 0.6112556197432439,
  "com_glance_path_vs_slot_path_max_abs_dfeat": 0.0,
  "iou_com_glance_stored_ours512": 0.6112556197432439,
  "single_vs_com_glance_stored_max_abs_diou": 0.0,
  "single_vs_com_glance_stored_mean_abs_diou": 0.0
 }
}
```
