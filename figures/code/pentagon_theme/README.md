# pentagon_carry_theme.pdf (Fig. 6) and pentagon_reset_theme.pdf (Fig. 12, supplementary)

The pentagons show the performance retention ratio: the score of each model as a share of its teacher's score (for RMSE,
the teacher's value over the model's) on DAVIS, YouTube-VOS, MOSE, ADE20K and NYUv2, after 16 glimpses and at the teacher's
FLOPs. In Fig. 6 the canvas is kept between frames. In Fig. 12 it is reset at every frame.

| File | What it is |
|---|---|
| `plot_pentagon_pair_theme.py` | draws both figures |
| `graph_data.json` | the teacher of each model, and the scores and GFLOPs of the teachers on the five tasks |
| `best_candidates.json` | the benchmark rows of each model on the five tasks: checkpoint, policy, canvas state, K, score and GFLOPs |

The script imports the style sheet from `../common/`. The keys in the data files say "aViT" and the labels in the figure say
"Ours".

## Run

    python plot_pentagon_pair_theme.py carry [OUTPUT_FOLDER]     # Fig. 6
    python plot_pentagon_pair_theme.py reset [OUTPUT_FOLDER]     # Fig. 12

Each command writes `pentagon_<state>_theme.pdf` and `.png`, and the numbers it draws as `recovery_<state>_theme.csv`, next
to the script or in `OUTPUT_FOLDER`. Without `carry` or `reset` the script draws four pentagons in a row (`pentagon_pair`),
which is not a figure in the paper.

## Needs

Python 3.11 with Matplotlib 3.11.2, NumPy 2.4.6 and seaborn 0.13.2. With these versions both outputs are identical to the
figures in the paper.
