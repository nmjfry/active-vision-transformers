#!/bin/bash
# Train a model with train_canvas.py as a Slurm job on one GPU.
#
# The models in the paper train for 100,000 steps at batch size 32, which takes about 22 hours on one GH200. If a job ends
# before the run is finished, submit it again. The run resumes from its last.pt.
#
#   export REPO=<this repository> RUNS=<folder for runs> DATA=<SA-V frames> WEIGHTS=<folder with the pretrained weights>
#   sbatch --export=ALL,NAME=avit512_s0 $REPO/slurm/train.sbatch                         # the model in the paper, 512 px scenes
#   sbatch --export=ALL,FRAME=720,NAME=avit720_s0 $REPO/slurm/train.sbatch               # the same on 720 px scenes
#   sbatch --export=ALL,BACKBONE=pe_spatial_b16,NAME=avit512_pe_s0 $REPO/slurm/train.sbatch   # another backbone (its WEIGHTS)
#
# NAME      name of the run (required). The run is saved to $RUNS/$NAME, and its log to $RUNS/$NAME.log.
# REPO      this repository
# RUNS      folder where runs are saved
# DATA      folder with the SA-V frames and index_train.json (from prepare_sav.py). You can set SAV_SQSH instead, to a
#           SquashFS image of that folder, which the job mounts with squashfuse.
# WEIGHTS   folder with the pretrained weights of the backbone
# BACKBONE  name of the backbone (avit/backbones.py, default dinov3_vitb16)
# FRAME     crop512 (the default) or 720
# STATS     statistics file of the target (default $RUNS/stats_<BACKBONE>_<FRAME>.pt). If the file does not exist, the first
#           job fits it on 2,048 training scenes.
# PYENV     optional: folder of a Python environment. Its bin is put first in PATH.
# SEED, STEPS  passed to train_canvas.py as --seed and --steps
# EXTRA     more options for train_canvas.py, e.g. EXTRA="--batch 8 --steps 20000"
#
# To fine-tune on glimpses with several fixations (README, "Training"), set TILE and FINETUNE_FROM. TILE=tile trains on token
# sets, and TILE=tilelv on token sets and level sets. FINETUNE_FROM is the last.pt of the finished source run. Also set its
# FRAME, BACKBONE and options (EXTRA). The defaults are then 15,000 steps at batch 16, with the learning rates times 0.3.
#   sbatch --export=ALL,TILE=tilelv,FINETUNE_FROM=$RUNS/avit512_s0/last.pt,NAME=avit512_tilelv15k_s0 $REPO/slurm/train.sbatch
#SBATCH --job-name=avit
#SBATCH --gpus=1
#SBATCH --time=12:00:00
#SBATCH --output=slurm_%x_%j.out
set -eu
NAME=${NAME:?export NAME, the run name}
REPO=${REPO:?export REPO, this repository}
RUNS=${RUNS:?export RUNS, the folder the runs are written to}
WEIGHTS=${WEIGHTS:?export WEIGHTS, the folder of the backbone weights}
FRAME=${FRAME:-crop512}
BACKBONE=${BACKBONE:-dinov3_vitb16}
STATS=${STATS:-$RUNS/stats_${BACKBONE}_$FRAME.pt}
SEED=${SEED:-0}
STEPS=${STEPS:-}
case "$FRAME" in crop512|720) ;; *) echo "FRAME must be crop512 or 720"; exit 2;; esac
[ -e "$RUNS/$NAME/DONE" ] && { echo "$NAME already finished ($RUNS/$NAME/DONE)"; exit 0; }
for f in "$WEIGHTS" "$REPO/train_canvas.py"; do
  [ -r "$f" ] || { echo "cannot read $f"; exit 2; }
done
# Use a temporary folder for this job only. The data-loading workers keep their sockets there, and the job hangs if a
# shared folder is removed while it is running.
export TMPDIR=${TMPDIR:-/tmp}/avit_${SLURM_JOB_ID:-$$}
mkdir -p "$TMPDIR" "$RUNS"
MNT=""
# Clean-up must not set the exit code, or a busy unmount would mark a finished job as failed.
cleanup() {
  if [ -n "$MNT" ]; then
    fusermount -u "$MNT" 2>/dev/null || { sleep 10; fusermount -u "$MNT" 2>/dev/null; } || fusermount -uz "$MNT" 2>/dev/null || true
  fi
  rm -rf "$TMPDIR" 2>/dev/null || true
}
trap 'rc=$?; cleanup; exit $rc' EXIT
if [ -n "${SAV_SQSH:-}" ]; then                            # the frames as a SquashFS image, mounted for this job
  MNT=$TMPDIR/sav
  mkdir -p "$MNT"
  squashfuse "$SAV_SQSH" "$MNT" || { echo "could not mount $SAV_SQSH"; exit 2; }
  DATA=$MNT
fi
DATA=${DATA:?export DATA, the folder of SA-V frames with index_train.json, or SAV_SQSH, a SquashFS image of it}
[ -f "$DATA/index_train.json" ] || { echo "no index_train.json in $DATA"; exit 2; }
[ -n "${PYENV:-}" ] && export PATH="$PYENV/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$REPO"
OPTS="--backbone $BACKBONE"
if [ -n "${TILE:-}" ]; then                                # a fine-tune on glimpses of several fixations (header)
  [ "$TILE" = tile ] || [ "$TILE" = tilelv ] || { echo "TILE must be tile or tilelv"; exit 2; }
  [ -r "${FINETUNE_FROM:?export FINETUNE_FROM, the last.pt of the source run}" ] || { echo "cannot read $FINETUNE_FROM"; exit 2; }
  OPTS="$OPTS --finetune-from $FINETUNE_FROM --tile --batch 16"
  if [ "$TILE" = tilelv ]; then OPTS="$OPTS --tile-levels 0.4,0.2,0.2,0.1,0.1"; fi   # an if, not $(test && echo): under set -e
  [ -n "$STEPS" ] || STEPS=15000                           # a failed test inside the substitution would end the job
fi
CMD="train_canvas.py --frame $FRAME $OPTS --name $NAME --out-root $RUNS --data $DATA --weights $WEIGHTS --stats $STATS --seed $SEED --workers 8 ${STEPS:+--steps $STEPS} ${EXTRA:-}"
echo "[$(date -u '+%F %T')] $NAME on $(hostname), git $(git rev-parse --short HEAD 2>/dev/null || echo none): python $CMD" | tee -a "$RUNS/$NAME.log"
python $CMD 2>&1 | tee -a "$RUNS/$NAME.log"
exit "${PIPESTATUS[0]}"
