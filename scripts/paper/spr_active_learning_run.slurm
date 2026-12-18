#!/bin/bash
# Active learning of a fracture property over the micrograph SVEs
# (scripts/paper/spr_active_learning_run.py), one GPU. Resubmitting with the same
# OUT continues: SVEs already simulated are kept, the rounds go on from history.csv.
# Also sourced by spr_active_learning_run_288.slurm (coarse, 8 h) and _480.slurm (fine, 24 h).
#   slurm/submit.sh scripts/paper/spr_active_learning_run.slurm
#   GRID=480 slurm/submit.sh --time=24:00:00 scripts/paper/spr_active_learning_run.slurm
#   CURE=0 N_INIT=10 ITERS=20 slurm/submit.sh scripts/paper/spr_active_learning_run.slurm
#   QOI=eps_f OUT=output/paper/spr_al_run_288_epsf slurm/submit.sh scripts/paper/spr_active_learning_run.slurm
# Needs the ensemble of the config on the cluster (output/ is not in git):
#   output/paper/spr_active_learning/{ensemble,reduced}.npz       (GRID=288)
#   output/paper/spr_active_learning_480/{ensemble,reduced}.npz   (GRID=480)
# The two grids are separate pools (680 / 684 SVEs, each with its own PCA): SVE indices
# and PC axes do not correspond between them.
#SBATCH --job-name=fftjax_spr
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=out/fftjax_spr_%j.log

set -euo pipefail
source "$SLURM_SUBMIT_DIR/slurm/setup.sh"

GRID=${GRID:-288}               # 288 | 480: picks the config (or set CONFIG directly)
case $GRID in
    288) config=configs/simulation/spr_simulate_288.yaml ;;
    480) config=configs/simulation/spr_simulate.yaml ;;
    *)   echo "GRID=$GRID: 288 or 480 (or set CONFIG)" >&2; exit 1 ;;
esac
CONFIG=${CONFIG:-$config}
CURE=${CURE:-1}                 # 1: cure residual stresses before the fracture run, 0: none
QOI=${QOI:-sigma_f}             # results.csv column: sigma_f | eps_f | E22
N_INIT=${N_INIT:-6}             # initial SVEs (farthest-point sampling)
ITERS=${ITERS:-6}               # acquisition rounds
BATCH=${BATCH:-1}               # SVEs per round
DIMS=${DIMS:-2}                 # PCA scores used as inputs (plus phi)
if [[ $CURE == 1 ]]; then cure=--cure; tag=cure; else cure=--no-cure; tag=nocure; fi
OUT=${OUT:-output/paper/spr_al_run_${GRID}_${tag}}

ensemble=$(python - "$CONFIG" <<'PY'
import sys, yaml
print(yaml.safe_load(open(sys.argv[1]))["ensemble"])
PY
)
for f in "$ensemble" "$(dirname "$ensemble")/reduced.npz"; do
    [[ -f $f ]] || { echo "Missing $f -- copy it from the workstation" >&2; exit 1; }
done
mkdir -p "$OUT"

echo "===== active learning: $CONFIG  $tag  QoI $QOI  $N_INIT initial + $ITERS x $BATCH  -> $OUT ====="
t0=$SECONDS
JAX_PLATFORMS=cuda python -u scripts/paper/spr_active_learning_run.py "$CONFIG" $cure \
    --qoi "$QOI" --n-init "$N_INIT" --iters "$ITERS" --batch "$BATCH" --dims "$DIMS" \
    --output "$OUT" --log-level run 2>&1 | tee -a "$OUT/run.log"
echo "wall: $((SECONDS - t0)) s"

grep -h "Devices\|fracture:\|^Round\|^Initial\|Pool prediction" "$OUT/run.log" || true
