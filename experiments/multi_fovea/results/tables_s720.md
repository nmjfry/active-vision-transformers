
**STT-B, 720 px scene**

| condition | n | tokens | GFLOPs | IoU | change from own single | better / worse |
|---|---|---|---|---|---|---|
| STT-B, single (unmodified path) | 1 | 172 | 31.2 | 0.600 ± 0.004 | reference |  |
| STT-B, single (new path) | 1 | 104 | 18.6 | 0.600 ± 0.004 | -0.000 ± 0.000 (0.000) | 0.16 / 0.16 |
| STT-B, independent, highest predicted IoU | 2 | 206 | 36.9 | 0.608 ± 0.004 | +0.009 ± 0.002 (0.002) | 0.30 / 0.29 |
| STT-B, independent, highest predicted IoU | 4 | 410 | 73.5 | 0.611 ± 0.004 | +0.011 ± 0.003 (0.003) | 0.39 / 0.37 |
| STT-B, independent, union | 2 | 206 | 36.9 | 0.639 ± 0.003 | +0.040 ± 0.002 (0.002) | 0.63 / 0.37 |
| STT-B, independent, union | 4 | 410 | 73.5 | 0.645 ± 0.003 | +0.045 ± 0.003 (0.004) | 0.55 / 0.45 |
| STT-B, joint, separate | 2 | 206 | 37.5 | 0.563 ± 0.004 | -0.037 ± 0.003 (0.003) | 0.39 / 0.60 |
| STT-B, joint, separate | 4 | 410 | 77.5 | 0.501 ± 0.004 | -0.098 ± 0.004 (0.004) | 0.29 / 0.71 |
| STT-B, joint, dropped | 2 | 201 | 36.6 | 0.567 ± 0.004 | -0.033 ± 0.003 (0.003) | 0.40 / 0.60 |
| STT-B, joint, dropped | 4 | 385 | 72.5 | 0.522 ± 0.004 | -0.078 ± 0.003 (0.004) | 0.32 / 0.68 |
| STT-B, joint, tile64 | 1 | 173 | 31.4 | 0.547 ± 0.004 | -0.053 ± 0.003 (0.003) | 0.31 / 0.69 |
| STT-B, joint, tile64 | 2 | 199 | 36.3 | 0.525 ± 0.003 | -0.074 ± 0.003 (0.004) | 0.30 / 0.70 |
| STT-B, joint, tile64 | 4 | 234 | 43.0 | 0.497 ± 0.003 | -0.103 ± 0.004 (0.004) | 0.29 / 0.71 |
| STT-B, joint, tile128 | 1 | 128 | 23.1 | 0.553 ± 0.004 | -0.046 ± 0.003 (0.003) | 0.31 / 0.68 |
| STT-B, joint, tile128 | 2 | 155 | 28.1 | 0.528 ± 0.003 | -0.072 ± 0.003 (0.004) | 0.31 / 0.69 |
| STT-B, joint, tile128 | 4 | 192 | 34.9 | 0.495 ± 0.003 | -0.104 ± 0.004 (0.004) | 0.29 / 0.71 |

**STT-B, 720 px scene: alternatives and diagnostics**

| condition | n | tokens | GFLOPs | IoU | change from own single | better / worse |
|---|---|---|---|---|---|---|
| STT-B, independent, oracle pick (diagnostic) | 2 | 206 | 36.9 | 0.668 ± 0.003 | +0.068 ± 0.002 (0.002) | 0.56 / 0.09 |
| STT-B, independent, oracle pick (diagnostic) | 4 | 410 | 73.5 | 0.714 ± 0.003 | +0.114 ± 0.003 (0.003) | 0.78 / 0.04 |
| STT-B, one fovea alone at fixation 2 (a mask pixel) | 1 | 102 | 18.3 | 0.580 ± 0.004 | -0.020 ± 0.004 (0.004) | 0.48 / 0.52 |
| STT-B, one fovea alone at fixation 3 (a mask pixel) | 1 | 102 | 18.3 | 0.580 ± 0.004 | -0.020 ± 0.004 (0.004) | 0.47 / 0.53 |
| STT-B, one fovea alone at fixation 4 (a mask pixel) | 1 | 102 | 18.3 | 0.578 ± 0.004 | -0.021 ± 0.004 (0.004) | 0.47 / 0.53 |
| STT-B, joint, separate, overlaps by the mean | 2 | 206 | 37.5 | 0.543 ± 0.004 | -0.057 ± 0.003 (0.003) | 0.38 / 0.61 |
| STT-B, joint, separate, overlaps by the mean | 4 | 410 | 77.5 | 0.443 ± 0.005 | -0.157 ± 0.004 (0.004) | 0.29 / 0.71 |
| STT-B, joint, dropped, overlaps by the mean | 2 | 201 | 36.6 | 0.558 ± 0.004 | -0.042 ± 0.003 (0.003) | 0.40 / 0.59 |
| STT-B, joint, dropped, overlaps by the mean | 4 | 385 | 72.5 | 0.505 ± 0.004 | -0.095 ± 0.004 (0.004) | 0.33 / 0.67 |
| STT-B, joint, separate, the first fovea's tokens alone (diagnostic) | 2 | 206 | 37.5 | 0.535 ± 0.004 | -0.065 ± 0.003 (0.003) | 0.32 / 0.68 |
| STT-B, joint, separate, the first fovea's tokens alone (diagnostic) | 4 | 410 | 77.5 | 0.459 ± 0.004 | -0.140 ± 0.004 (0.004) | 0.25 / 0.74 |
| STT-B, joint, tile64, nearest slot of any side | 1 | 173 | 31.4 | 0.559 ± 0.004 | -0.041 ± 0.003 (0.003) | 0.33 / 0.66 |
| STT-B, joint, tile64, nearest slot of any side | 2 | 199 | 36.3 | 0.544 ± 0.004 | -0.056 ± 0.003 (0.003) | 0.32 / 0.68 |
| STT-B, joint, tile64, nearest slot of any side | 4 | 234 | 43.0 | 0.518 ± 0.003 | -0.082 ± 0.004 (0.004) | 0.30 / 0.70 |
| STT-B, joint, tile128, nearest slot of any side | 1 | 128 | 23.1 | 0.558 ± 0.004 | -0.042 ± 0.003 (0.003) | 0.33 / 0.66 |
| STT-B, joint, tile128, nearest slot of any side | 2 | 155 | 28.1 | 0.541 ± 0.004 | -0.059 ± 0.003 (0.004) | 0.32 / 0.68 |
| STT-B, joint, tile128, nearest slot of any side | 4 | 192 | 34.9 | 0.511 ± 0.003 | -0.089 ± 0.004 (0.004) | 0.29 / 0.71 |

**src720, 720 px scene**

| condition | n | tokens | GFLOPs | IoU | change from own single | better / worse |
|---|---|---|---|---|---|---|
| src720, single | 1 | 104 | 23.8 | 0.648 ± 0.003 | reference |  |
| src720, sequential | 2 | 206 | 47.2 | 0.661 ± 0.003 | +0.013 ± 0.001 (0.001) | 0.64 / 0.35 |
| src720, sequential | 4 | 410 | 94.1 | 0.671 ± 0.003 | +0.023 ± 0.001 (0.001) | 0.70 / 0.30 |
| src720, joint, separate | 2 | 206 | 47.3 | 0.653 ± 0.003 | +0.005 ± 0.001 (0.001) | 0.55 / 0.45 |
| src720, joint, separate | 4 | 410 | 97.0 | 0.648 ± 0.003 | -0.000 ± 0.001 (0.001) | 0.51 / 0.48 |
| src720, joint, dropped | 2 | 201 | 46.2 | 0.653 ± 0.003 | +0.005 ± 0.001 (0.001) | 0.54 / 0.46 |
| src720, joint, dropped | 4 | 385 | 90.8 | 0.649 ± 0.003 | +0.001 ± 0.001 (0.001) | 0.53 / 0.47 |
| src720, joint, tile64 | 1 | 173 | 39.8 | 0.656 ± 0.003 | +0.008 ± 0.001 (0.001) | 0.56 / 0.44 |
| src720, joint, tile64 | 2 | 199 | 45.8 | 0.658 ± 0.003 | +0.010 ± 0.001 (0.001) | 0.58 / 0.42 |
| src720, joint, tile64 | 4 | 234 | 54.1 | 0.661 ± 0.003 | +0.013 ± 0.001 (0.001) | 0.60 / 0.40 |
| src720, joint, tile128 | 1 | 128 | 29.4 | 0.657 ± 0.003 | +0.009 ± 0.001 (0.001) | 0.56 / 0.44 |
| src720, joint, tile128 | 2 | 155 | 35.6 | 0.659 ± 0.003 | +0.011 ± 0.001 (0.001) | 0.58 / 0.42 |
| src720, joint, tile128 | 4 | 192 | 44.2 | 0.663 ± 0.003 | +0.015 ± 0.001 (0.001) | 0.60 / 0.39 |
| src720, sequential, COM last (alternative) | 2 | 206 | 47.2 | 0.662 ± 0.003 | +0.014 ± 0.001 (0.001) | 0.67 / 0.32 |
| src720, sequential, COM last (alternative) | 4 | 410 | 94.1 | 0.670 ± 0.003 | +0.022 ± 0.001 (0.001) | 0.71 / 0.29 |
| src720, single through the per-token path (check) | 1 | 104 | 23.8 | 0.648 ± 0.003 | +0.000 ± 0.000 (0.000) | 0.00 / 0.00 |

**tile720, 720 px scene**

| condition | n | tokens | GFLOPs | IoU | change from own single | better / worse |
|---|---|---|---|---|---|---|
| tile720, single | 1 | 104 | 23.8 | 0.650 ± 0.003 | reference |  |
| tile720, sequential | 2 | 206 | 47.2 | 0.663 ± 0.003 | +0.013 ± 0.001 (0.001) | 0.65 / 0.35 |
| tile720, sequential | 4 | 410 | 94.1 | 0.672 ± 0.003 | +0.023 ± 0.001 (0.001) | 0.69 / 0.31 |
| tile720, joint, separate | 2 | 206 | 47.3 | 0.664 ± 0.003 | +0.014 ± 0.001 (0.001) | 0.63 / 0.36 |
| tile720, joint, separate | 4 | 410 | 97.0 | 0.671 ± 0.003 | +0.021 ± 0.001 (0.001) | 0.67 / 0.33 |
| tile720, joint, dropped | 2 | 201 | 46.2 | 0.663 ± 0.003 | +0.013 ± 0.001 (0.001) | 0.62 / 0.38 |
| tile720, joint, dropped | 4 | 385 | 90.8 | 0.670 ± 0.003 | +0.020 ± 0.001 (0.001) | 0.67 / 0.33 |
| tile720, joint, tile64 | 1 | 173 | 39.8 | 0.665 ± 0.003 | +0.015 ± 0.001 (0.001) | 0.61 / 0.39 |
| tile720, joint, tile64 | 2 | 199 | 45.8 | 0.670 ± 0.003 | +0.020 ± 0.001 (0.001) | 0.64 / 0.35 |
| tile720, joint, tile64 | 4 | 234 | 54.1 | 0.676 ± 0.003 | +0.026 ± 0.001 (0.001) | 0.67 / 0.32 |
| tile720, joint, tile128 | 1 | 128 | 29.4 | 0.662 ± 0.003 | +0.013 ± 0.001 (0.001) | 0.59 / 0.41 |
| tile720, joint, tile128 | 2 | 155 | 35.6 | 0.668 ± 0.003 | +0.018 ± 0.001 (0.001) | 0.62 / 0.37 |
| tile720, joint, tile128 | 4 | 192 | 44.2 | 0.675 ± 0.003 | +0.025 ± 0.001 (0.001) | 0.67 / 0.33 |
| tile720, sequential, COM last (alternative) | 2 | 206 | 47.2 | 0.663 ± 0.003 | +0.013 ± 0.001 (0.001) | 0.66 / 0.33 |
| tile720, sequential, COM last (alternative) | 4 | 410 | 94.1 | 0.671 ± 0.003 | +0.022 ± 0.001 (0.001) | 0.71 / 0.29 |
| tile720, single through the per-token path (check) | 1 | 104 | 23.8 | 0.650 ± 0.003 | +0.000 ± 0.000 (0.000) | 0.00 / 0.00 |

**tilelv720, 720 px scene**

| condition | n | tokens | GFLOPs | IoU | change from own single | better / worse |
|---|---|---|---|---|---|---|
| tilelv720, single | 1 | 104 | 23.8 | 0.650 ± 0.003 | reference |  |
| tilelv720, sequential | 2 | 206 | 47.2 | 0.663 ± 0.003 | +0.013 ± 0.001 (0.001) | 0.65 / 0.35 |
| tilelv720, sequential | 4 | 410 | 94.1 | 0.672 ± 0.003 | +0.022 ± 0.001 (0.001) | 0.70 / 0.30 |
| tilelv720, joint, separate | 2 | 206 | 47.3 | 0.663 ± 0.003 | +0.013 ± 0.001 (0.001) | 0.63 / 0.36 |
| tilelv720, joint, separate | 4 | 410 | 97.0 | 0.670 ± 0.003 | +0.021 ± 0.001 (0.001) | 0.66 / 0.34 |
| tilelv720, joint, dropped | 2 | 201 | 46.2 | 0.662 ± 0.003 | +0.013 ± 0.001 (0.001) | 0.63 / 0.37 |
| tilelv720, joint, dropped | 4 | 385 | 90.8 | 0.670 ± 0.003 | +0.020 ± 0.001 (0.001) | 0.66 / 0.34 |
| tilelv720, joint, tile64 | 1 | 173 | 39.8 | 0.664 ± 0.003 | +0.014 ± 0.001 (0.001) | 0.60 / 0.39 |
| tilelv720, joint, tile64 | 2 | 199 | 45.8 | 0.669 ± 0.003 | +0.019 ± 0.001 (0.001) | 0.64 / 0.36 |
| tilelv720, joint, tile64 | 4 | 234 | 54.1 | 0.675 ± 0.003 | +0.025 ± 0.001 (0.001) | 0.68 / 0.32 |
| tilelv720, joint, tile128 | 1 | 128 | 29.4 | 0.662 ± 0.003 | +0.012 ± 0.001 (0.001) | 0.58 / 0.41 |
| tilelv720, joint, tile128 | 2 | 155 | 35.6 | 0.668 ± 0.003 | +0.018 ± 0.001 (0.001) | 0.62 / 0.37 |
| tilelv720, joint, tile128 | 4 | 192 | 44.2 | 0.674 ± 0.003 | +0.024 ± 0.001 (0.001) | 0.67 / 0.33 |
| tilelv720, sequential, COM last (alternative) | 2 | 206 | 47.2 | 0.663 ± 0.003 | +0.013 ± 0.001 (0.001) | 0.67 / 0.33 |
| tilelv720, sequential, COM last (alternative) | 4 | 410 | 94.1 | 0.671 ± 0.003 | +0.022 ± 0.001 (0.001) | 0.71 / 0.29 |
| tilelv720, single through the per-token path (check) | 1 | 104 | 23.8 | 0.650 ± 0.003 | +0.000 ± 0.000 (0.000) | 0.00 / 0.00 |

**STT-B: how well the pattern's slots stand for the boxes of each token set**

| token set | n | slot rule | tokens | mean distance, box centre to slot centre (px) | boxes whose side differs from the slot's | boxes whose position embedding another box has too |
|---|---|---|---|---|---|---|
| single | 1 | own slot | 104 | 0.0 | 0.00 | 0.00 |
| separate | 2 | own slot | 206 | 0.0 | 0.00 | 0.95 |
| separate | 4 | own slot | 410 | 0.0 | 0.00 | 0.98 |
| dropped | 2 | own slot | 201 | 0.0 | 0.00 | 0.95 |
| dropped | 4 | own slot | 385 | 0.0 | 0.00 | 0.98 |
| tile64 | 1 | nearest slot of the box's side | 173 | 91.3 | 0.00 | 0.84 |
| tile64 | 1 | nearest slot of any side | 173 | 28.2 | 0.59 | 0.72 |
| tile64 | 2 | nearest slot of the box's side | 199 | 80.8 | 0.00 | 0.90 |
| tile64 | 2 | nearest slot of any side | 199 | 25.8 | 0.55 | 0.82 |
| tile64 | 4 | nearest slot of the box's side | 234 | 70.2 | 0.00 | 0.93 |
| tile64 | 4 | nearest slot of any side | 234 | 23.3 | 0.50 | 0.87 |
| tile128 | 1 | nearest slot of the box's side | 128 | 43.1 | 0.00 | 0.75 |
| tile128 | 1 | nearest slot of any side | 128 | 24.4 | 0.43 | 0.52 |
| tile128 | 2 | nearest slot of the box's side | 155 | 38.5 | 0.00 | 0.84 |
| tile128 | 2 | nearest slot of any side | 155 | 22.1 | 0.40 | 0.70 |
| tile128 | 4 | nearest slot of the box's side | 192 | 34.1 | 0.00 | 0.88 |
| tile128 | 4 | nearest slot of any side | 192 | 19.8 | 0.37 | 0.79 |

**Change from own single by subset (mean paired difference in IoU)**

| condition | n | all (5507) | com_inside (5120) | com_outside (387) | small (2824) | medium (1832) | large (851) |
|---|---|---|---|---|---|---|---|
| stt_ref (IoU) | 1 | 0.600 | 0.633 | 0.154 | 0.625 | 0.595 | 0.525 |
| stt_indep_best | 2 | +0.009 | +0.001 | +0.107 | +0.003 | +0.012 | +0.021 |
| stt_indep_best | 4 | +0.011 | +0.001 | +0.142 | +0.003 | +0.019 | +0.022 |
| stt_indep_union | 2 | +0.040 | +0.031 | +0.160 | +0.003 | +0.063 | +0.112 |
| stt_indep_union | 4 | +0.045 | +0.031 | +0.225 | -0.022 | +0.079 | +0.194 |
| stt_joint_separate | 2 | -0.037 | -0.045 | +0.068 | -0.036 | -0.033 | -0.047 |
| stt_joint_separate | 4 | -0.098 | -0.113 | +0.099 | -0.108 | -0.082 | -0.101 |
| stt_joint_dropped | 2 | -0.033 | -0.041 | +0.069 | -0.035 | -0.027 | -0.039 |
| stt_joint_dropped | 4 | -0.078 | -0.092 | +0.113 | -0.090 | -0.063 | -0.073 |
| stt_joint_tile64 | 1 | -0.053 | -0.057 | +0.010 | -0.075 | -0.032 | -0.021 |
| stt_joint_tile64 | 2 | -0.074 | -0.086 | +0.074 | -0.113 | -0.044 | -0.012 |
| stt_joint_tile64 | 4 | -0.103 | -0.120 | +0.124 | -0.156 | -0.076 | +0.015 |
| stt_joint_tile128 | 1 | -0.046 | -0.051 | +0.008 | -0.076 | -0.028 | +0.014 |
| stt_joint_tile128 | 2 | -0.072 | -0.083 | +0.077 | -0.115 | -0.044 | +0.014 |
| stt_joint_tile128 | 4 | -0.104 | -0.121 | +0.120 | -0.159 | -0.081 | +0.027 |
| stt_joint_tile64_nearest | 1 | -0.041 | -0.044 | +0.002 | -0.053 | -0.047 | +0.012 |
| stt_joint_tile64_nearest | 2 | -0.056 | -0.065 | +0.071 | -0.075 | -0.057 | +0.009 |
| stt_joint_tile64_nearest | 4 | -0.082 | -0.096 | +0.115 | -0.107 | -0.078 | -0.006 |
| stt_joint_tile128_nearest | 1 | -0.042 | -0.046 | +0.005 | -0.055 | -0.050 | +0.017 |
| stt_joint_tile128_nearest | 2 | -0.059 | -0.069 | +0.070 | -0.077 | -0.061 | +0.006 |
| stt_joint_tile128_nearest | 4 | -0.089 | -0.104 | +0.110 | -0.113 | -0.087 | -0.013 |
| src720_single (IoU) | 1 | 0.648 | 0.682 | 0.206 | 0.622 | 0.666 | 0.696 |
| src720_seq | 2 | +0.013 | +0.014 | +0.005 | +0.011 | +0.018 | +0.010 |
| src720_seq | 4 | +0.023 | +0.024 | +0.013 | +0.021 | +0.029 | +0.018 |
| src720_joint_separate | 2 | +0.005 | +0.005 | +0.007 | +0.001 | +0.012 | +0.004 |
| src720_joint_separate | 4 | -0.000 | -0.001 | +0.016 | -0.008 | +0.011 | +0.004 |
| src720_joint_dropped | 2 | +0.005 | +0.004 | +0.010 | -0.000 | +0.012 | +0.003 |
| src720_joint_dropped | 4 | +0.001 | +0.000 | +0.016 | -0.008 | +0.012 | +0.007 |
| src720_joint_tile64 | 1 | +0.008 | +0.008 | +0.010 | +0.006 | +0.011 | +0.009 |
| src720_joint_tile64 | 2 | +0.010 | +0.010 | +0.009 | +0.007 | +0.014 | +0.009 |
| src720_joint_tile64 | 4 | +0.013 | +0.013 | +0.011 | +0.010 | +0.019 | +0.010 |
| src720_joint_tile128 | 1 | +0.009 | +0.009 | +0.003 | +0.009 | +0.012 | +0.001 |
| src720_joint_tile128 | 2 | +0.011 | +0.012 | +0.005 | +0.011 | +0.015 | +0.004 |
| src720_joint_tile128 | 4 | +0.015 | +0.015 | +0.007 | +0.014 | +0.020 | +0.008 |
| tile720_single (IoU) | 1 | 0.650 | 0.684 | 0.202 | 0.627 | 0.665 | 0.694 |
| tile720_seq | 2 | +0.013 | +0.014 | +0.009 | +0.010 | +0.019 | +0.012 |
| tile720_seq | 4 | +0.023 | +0.023 | +0.014 | +0.019 | +0.029 | +0.019 |
| tile720_joint_separate | 2 | +0.014 | +0.014 | +0.005 | +0.012 | +0.019 | +0.007 |
| tile720_joint_separate | 4 | +0.021 | +0.022 | +0.008 | +0.019 | +0.028 | +0.015 |
| tile720_joint_dropped | 2 | +0.013 | +0.013 | +0.008 | +0.012 | +0.018 | +0.007 |
| tile720_joint_dropped | 4 | +0.020 | +0.021 | +0.010 | +0.017 | +0.028 | +0.014 |
| tile720_joint_tile64 | 1 | +0.015 | +0.016 | +0.005 | +0.017 | +0.014 | +0.009 |
| tile720_joint_tile64 | 2 | +0.020 | +0.021 | +0.003 | +0.022 | +0.021 | +0.010 |
| tile720_joint_tile64 | 4 | +0.026 | +0.028 | +0.003 | +0.028 | +0.029 | +0.012 |
| tile720_joint_tile128 | 1 | +0.013 | +0.013 | +0.001 | +0.017 | +0.011 | +0.000 |
| tile720_joint_tile128 | 2 | +0.018 | +0.019 | +0.002 | +0.022 | +0.018 | +0.003 |
| tile720_joint_tile128 | 4 | +0.025 | +0.027 | +0.002 | +0.028 | +0.027 | +0.009 |
| tilelv720_single (IoU) | 1 | 0.650 | 0.683 | 0.202 | 0.626 | 0.665 | 0.694 |
| tilelv720_seq | 2 | +0.013 | +0.014 | +0.009 | +0.011 | +0.019 | +0.011 |
| tilelv720_seq | 4 | +0.022 | +0.023 | +0.013 | +0.020 | +0.029 | +0.018 |
| tilelv720_joint_separate | 2 | +0.013 | +0.014 | +0.006 | +0.012 | +0.019 | +0.007 |
| tilelv720_joint_separate | 4 | +0.021 | +0.022 | +0.009 | +0.019 | +0.027 | +0.014 |
| tilelv720_joint_dropped | 2 | +0.013 | +0.013 | +0.009 | +0.011 | +0.018 | +0.006 |
| tilelv720_joint_dropped | 4 | +0.020 | +0.020 | +0.013 | +0.017 | +0.028 | +0.013 |
| tilelv720_joint_tile64 | 1 | +0.014 | +0.015 | +0.006 | +0.016 | +0.015 | +0.008 |
| tilelv720_joint_tile64 | 2 | +0.019 | +0.021 | +0.004 | +0.021 | +0.022 | +0.009 |
| tilelv720_joint_tile64 | 4 | +0.025 | +0.027 | +0.005 | +0.026 | +0.030 | +0.012 |
| tilelv720_joint_tile128 | 1 | +0.012 | +0.013 | +0.002 | +0.016 | +0.012 | +0.000 |
| tilelv720_joint_tile128 | 2 | +0.018 | +0.019 | +0.003 | +0.021 | +0.019 | +0.003 |
| tilelv720_joint_tile128 | 4 | +0.024 | +0.026 | +0.003 | +0.027 | +0.028 | +0.009 |

**Checks on every object**

```json
{
 "scene": 720,
 "objects": 5507,
 "stt": {
  "iou_unmodified_path_here": 0.5996874528907962,
  "iou_new_path_single": 0.5996842977441872,
  "iou_com_glance_stt720": 0.5996874528907962,
  "unmodified_here_vs_com_glance_max_abs_diou": 0.0,
  "objects_with_identical_mask": 3652,
  "objects_with_any_pixel_different": 1855,
  "differing_pixels_max": 42,
  "differing_pixels_mean": 1.177047394225531,
  "differing_pixels_total_share": 5.108712648548312e-06,
  "max_abs_dlogit_max": 0.010599136352539062,
  "max_abs_dlogit_median": 0.005322456359863281,
  "new_vs_unmodified_max_abs_diou": 0.002048340843916474,
  "new_vs_unmodified_mean_abs_diou": 6.484691657132276e-05
 },
 "src720": {
  "iou_single_slot_path": 0.6481493591803653,
  "iou_single_token_path": 0.6481493591803653,
  "token_vs_slot_path_max_abs_dfeat": 0.0,
  "token_vs_slot_path_max_abs_diou": 0.0,
  "iou_com_glance_stored_ours720": 0.6481493591803653,
  "single_vs_com_glance_stored_max_abs_diou": 0.0,
  "single_vs_com_glance_stored_mean_abs_diou": 0.0
 },
 "tile720": {
  "iou_single_slot_path": 0.6498460635325911,
  "iou_single_token_path": 0.6498460635325911,
  "token_vs_slot_path_max_abs_dfeat": 0.0,
  "token_vs_slot_path_max_abs_diou": 0.0
 },
 "tilelv720": {
  "iou_single_slot_path": 0.649630559161941,
  "iou_single_token_path": 0.649630559161941,
  "token_vs_slot_path_max_abs_dfeat": 0.0,
  "token_vs_slot_path_max_abs_diou": 0.0
 }
}
```
