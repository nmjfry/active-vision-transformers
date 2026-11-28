# Three files from the teaser viewer

`com_glance` uses the mask head of the teaser viewer in two ways. The NYUv2 mask head (`head_mask_nyu.pt`) is fine-tuned
from it, and the "teaser head" rows of the benchmark use it unchanged. This folder contains the three files that define it:

| File | What it is |
|---|---|
| `decoders.py` | the architecture of the heads. `../heads.py` repeats it so that the weights load |
| `train_decoders.py` | the training script for the depth and mask heads of the viewer |
| `head_mask.json` | the training record of the viewer's mask head, `head_mask.pt` |

The viewer is in `viewers/teaser3d/` in this repository. Its mask head was trained on object masks from YouTube-VOS and
SA-1B.

The weights are not included. Put `head_mask.pt` in `$EXPERIMENTS_WORK/com_glance/teaser3d_copy/` (see `../../README.md`).
`train_decoders.py` takes the training data with `--data` and reads the statistics of the 720 px model from
`every3_loop_720.pt` in `AVIT_MODELS`.
