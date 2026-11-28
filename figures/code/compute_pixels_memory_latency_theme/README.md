# compute_pixels_memory_latency_theme.pdf (Fig. 8)

The five-panel figure on glimpse strategy, pixel budget, memory and latency.

| File | What it is |
|---|---|
| `plot_theme.py` | draws the figure |
| `two_data_loop1.json` | panels (a) to (c): for each model and policy, DAVIS 2017 J&F, GFLOPs per frame and the share of pixels sampled at 1, 2, 4, 8 and 16 glimpses, plus the values for DINOv3-B |
| `cosine_carry_reset.csv` | panel (d): cosine similarity with the DINOv3-B features, with the canvas kept and reset, on DAVIS 2017, YouTube-VOS and MOSE |
| `breakdown_digitised.csv` | panel (e): the time of each part on three devices |

The script imports the style sheet from `../common/`. The data files use the policy names of the benchmark: Obj-Tile is
`BOX-MFO-T64`, Obj-Overlap is `BOX-MFO` and Obj is `BOX-CYC`.

## Run

    python plot_theme.py [OUTPUT_FOLDER]

This writes `compute_pixels_memory_latency_theme.pdf` and `.png` next to the script, or in `OUTPUT_FOLDER`.

## Needs

Python 3.11 with Matplotlib 3.7.5, NumPy 1.26.4 and seaborn 0.13.2:

    pip install 'matplotlib==3.7.5' 'numpy<2' seaborn

The Matplotlib version matters. With 3.7.5 the output is identical to the figure in the paper. Matplotlib 3.11.2 lays the
figure out a few pixels differently.
