#!/bin/bash
# Paired active learning over the micrograph SVEs (scripts/paper/spr_active_learning_paired.py):
# every selected SVE with and without the cure, fracture up to failure, permeation of the
# failed state. One driver, one job process per GPU:
#   2 GPUs (default): the cure and the no-cure run of an SVE side by side
#   4 GPUs          : two SVEs per case at a time, nothing else to change
# Resubmitting with the same OUT continues: finished jobs are kept, the rounds go on from
# history.csv.
#   slurm/submit.sh scripts/paper/spr_active_learning_paired.slurm
#   slurm/submit.sh --gres=gpu:4 --mem=96G scripts/paper/spr_active_learning_paired.slurm
#   N_INIT=12 N_TEST=40 ITERS=12 BATCH=4 slurm/submit.sh scripts/paper/spr_active_learning_paired.slurm
#   ACQUIRE="sigma_f_cure" OUT=output/paper/spr_al_paired_sigma slurm/submit.sh scripts/paper/spr_active_learning_paired.slurm
# Another surrogate on the SVEs of an earlier run (FROM: its roles and results are copied, no
# job is repeated, the rounds go on after its last one):
#   KERNEL=composite DIMS=3 FROM=output/paper/spr_al_paired OUT=output/paper/spr_al_paired_composite \
#       ITERS=24 slurm/submit.sh --gres=gpu:4 --mem=96G scripts/paper/spr_active_learning_paired.slurm
# Needs the ensemble of the config on the cluster (output/ is not in git):
#   output/paper/spr_active_learning_576/{ensemble,reduced}.npz
# Cost per SVE on one H100 at 576^2, from the example runs: cure ~2 min, fracture 3-5 min,
# permeation of one state on the mirrored cell ~1 min. Default 12 + 40 + 12 x 4 = 100 SVEs,
# 200 jobs: about 16-20 GPU hours, so 8-10 h on 2 GPUs.
# Disk: only the last fracture increment is stored, about 60 MB per job.
#SBATCH --job-name=fftjax_alp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:2
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=out/fftjax_alp_%j.log

set -euo pipefail
source "$SLURM_SUBMIT_DIR/slurm/setup.sh"
export JAX_PLATFORMS=${JAX_PLATFORMS:-cuda}      # for the jobs; the driver fits its GPs on the CPU

CONFIG=${CONFIG:-configs/simulation/spr_simulate.yaml}   # the paper setup, 576 px windows
OUT=${OUT:-output/paper/spr_al_paired}
N_INIT=${N_INIT:-12}            # initial SVEs (farthest-point sampling)
N_TEST=${N_TEST:-40}            # random test SVEs, never trained on
ITERS=${ITERS:-12}              # acquisition rounds
BATCH=${BATCH:-4}               # SVEs per round
DIMS=${DIMS:-2}                 # PCA scores used as inputs (plus phi)
CLUSTERING=${CLUSTERING:-none}  # none | total | directional: clustering index as further input
KERNEL=${KERNEL:-matern}        # matern | composite (linear in phi + Matern with a length per input)
FROM=${FROM:-}                  # earlier run whose SVEs start this one (only into a new OUT)
ACQUIRE=${ACQUIRE:-"sigma_f_cure logP_cure"}     # targets that drive the selection
D_CR=${D_CR:-0.5}               # crack threshold of the permeation

ensemble=$(python - "$CONFIG" <<'PY'
import sys, yaml
print(yaml.safe_load(open(sys.argv[1]))["ensemble"])
PY
)
for f in "$ensemble" "$(dirname "$ensemble")/reduced.npz"; do
    [[ -f $f ]] || { echo "Missing $f -- copy it from the workstation" >&2; exit 1; }
done
mkdir -p "$OUT"
if [[ -n $FROM && ! -f $OUT/history.csv ]]; then
    # The roles, the fracture rows and the permeation tables are all the driver reads; the
    # fields stay in FROM.
    [[ -f $FROM/history.csv ]] || { echo "Missing $FROM/history.csv" >&2; exit 1; }
    cp "$FROM/history.csv" "$OUT/"
    for c in cure nocure; do
        mkdir -p "$OUT/$c"; cp "$FROM/$c/results.csv" "$OUT/$c/"
        for d in "$FROM/$c"/sve_*; do
            [[ -f $d/permeation_al.csv ]] || continue
            mkdir -p "$OUT/$c/$(basename "$d")"; cp "$d/permeation_al.csv" "$OUT/$c/$(basename "$d")/"
        done
    done
    echo "Started from $FROM: $(($(wc -l < "$OUT/history.csv") - 1)) SVEs"
fi

echo "===== paired active learning: $CONFIG  $N_INIT initial + $N_TEST test + $ITERS x $BATCH  -> $OUT ====="
echo "GPUs: ${CUDA_VISIBLE_DEVICES:-none visible}"
t0=$SECONDS
# shellcheck disable=SC2086   # ACQUIRE is a list
python -u scripts/paper/spr_active_learning_paired.py "$CONFIG" --output "$OUT" \
    --n-init "$N_INIT" --n-test "$N_TEST" --iters "$ITERS" --batch "$BATCH" --dims "$DIMS" --clustering "$CLUSTERING" \
    --acquire $ACQUIRE --d-cr "$D_CR" --kernel "$KERNEL" 2>&1 | tee -a "$OUT/run.log"
echo "wall: $((SECONDS - t0)) s"
