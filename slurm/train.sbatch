#!/bin/bash
# One run of train_canvas.py as a Slurm job on one GPU. The paper's models train for 100,000 steps at batch 32 on one GH200
# (about 22 hours); a job that ends before its run does is resubmitted and resumes from the run's last.pt.
#
#   export REPO=<this repository> RUNS=<where runs are written> DATA=<SA-V's frames> WEIGHTS=<the backbone's weights folder>
#   sbatch --export=ALL,NAME=avit512_s0 $REPO/slurm/train.sbatch                         # the paper's model, 512 px crop
#   sbatch --export=ALL,FRAME=720,NAME=avit720_s0 $REPO/slurm/train.sbatch               # the same in the 720 px frame
#   sbatch --export=ALL,BACKBONE=pe_spatial_b16,NAME=avit512_pe_s0 $REPO/slurm/train.sbatch   # another backbone (its WEIGHTS)
#
# NAME      the run's name (required); the run is written to $RUNS/$NAME, its log to $RUNS/$NAME.log
# REPO      this repository; RUNS: the folder the runs are written to
# DATA      the folder of SA-V's frames, with index_train.json (avit/data.py); or SAV_SQSH, a SquashFS image of that
#           folder, which the job mounts with squashfuse
# WEIGHTS   the backbone's weights folder; BACKBONE: its name (avit/backbones.py; default dinov3_vitb16)
# FRAME     crop512 (the default) or 720
# STATS     the target's statistics (default $RUNS/stats_<BACKBONE>_<FRAME>.pt), fitted on 2,048 training scenes by the first
#           job that finds them missing
# PYENV     optional: a Python environment's folder (its bin goes first in PATH)
# SEED, STEPS, EXTRA (further options of train_canvas.py, e.g. EXTRA="--batch 8 --steps 20000")
#
# A fine-tune on glimpses of several fixations (README, "Several fixations in one glimpse"): TILE=tile (token sets) or TILE=tilelv (token
# sets and level sets) with FINETUNE_FROM, the finished source run's last.pt, and the source's FRAME, BACKBONE and options
# (EXTRA); 15,000 steps at batch 16 by default, learning rates times 0.3:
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
# A temporary folder of this job's own: the data-loading workers keep their sockets there, and a shared one removed under a
# running job leaves it hanging.
export TMPDIR=${TMPDIR:-/tmp}/avit_${SLURM_JOB_ID:-$$}
mkdir -p "$TMPDIR" "$RUNS"
MNT=""
# Clean-up must not decide the job's exit code (an unmount that finds the mount busy would mark a finished job failed).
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
