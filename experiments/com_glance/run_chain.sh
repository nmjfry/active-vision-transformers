#!/bin/bash
# Steps after the train features, one at a time, 12 threads each. Run from this folder, with PYTHON (default python) and
# the settings of experiments/shared/paths.py; the weights and logs go to $EXPERIMENTS_WORK/com_glance.
set -e
: "${EXPERIMENTS_WORK:?set EXPERIMENTS_WORK (experiments/README.md, Settings)}"
cd "$(dirname "$0")"
export OMP_NUM_THREADS=12 PYTHONDONTWRITEBYTECODE=1
PY=${PYTHON:-python}
W=$EXPERIMENTS_WORK/com_glance
while [ ! -f "$W/feats/train_DONE" ]; do sleep 30; done
$PY train_heads.py --task depth --steps 4000 --eval-every 1000 --out "$W/head_depth_nyu.pt" > "$W/logs_train_depth.log" 2>&1
$PY extract_feats.py --split test > "$W/logs_extract_test.log" 2>&1
$PY train_heads.py --task mask --init "$W/teaser3d_copy/head_mask.pt" --eval-only --out results/mask_teaser_heldout.json > "$W/logs_mask_teaser_eval.log" 2>&1
$PY train_heads.py --task mask --init "$W/teaser3d_copy/head_mask.pt" --lr 3e-4 --steps 3000 --eval-every 1000 --out "$W/head_mask_nyu.pt" > "$W/logs_train_mask.log" 2>&1
echo done > "$W/CHAIN_DONE"
