#!/bin/bash
# Benchmark 1 (elastic random fiber RVE, phi sweep x 5 load cases) three ways in
# one allocation: CPU single device, CPU sharded over virtual devices, GPU.
# Same seeds and grid in all three runs, so the results must agree.
#   slurm/submit.sh benchmark/benchmark_1/benchmark_1.slurm
#   PHI=0.55 LOADING=tension_x slurm/submit.sh benchmark/benchmark_1/benchmark_1.slurm
# Fields (.h5/.xdmf) are not written by default, only the *_history.csv results:
#   WRITE_FIELDS=1 slurm/submit.sh benchmark/benchmark_1/benchmark_1.slurm
#SBATCH --job-name=fftjax_b1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=6:00:00
#SBATCH --output=out/fftjax_b1_%j.log

set -euo pipefail
source "$SLURM_SUBMIT_DIR/slurm/setup.sh"

LOADING=${LOADING:-all}
REALIZATIONS=${REALIZATIONS:-5}
SEED=${SEED:-0}
# grids are rounded up to a multiple of SHARDS (< 1.5 % voxel size change) so
# the sharded run splits fully; the other runs use the same grid
SHARDS=${SHARDS:-6}
OUT=output/benchmark/benchmark_1/slurm_${SLURM_JOB_ID:-local}
mkdir -p "$OUT"
args=(--loading "$LOADING" --realizations "$REALIZATIONS" --seed "$SEED" --grid-multiple "$SHARDS")
[[ -n "${PHI:-}" ]] && args+=(--phi "$PHI")
[[ ${WRITE_FIELDS:-0} == 1 ]] && args+=(--write-fields)

run() {   # run <label> <env...>
    local label=$1; shift
    echo "===== $label: $* ====="
    local t0=$SECONDS
    env "$@" python -u benchmark/benchmark_1/elastic_random_periodic.py "${args[@]}" --out "$OUT/$label" \
        > "$OUT/$label.log" 2>&1 || echo "$label FAILED (see $OUT/$label.log)"
    echo "$label,$((SECONDS - t0))" | tee -a "$OUT/wall_times.csv"
}

echo "label,wall_s" > "$OUT/wall_times.csv"

run gpu         JAX_PLATFORMS=cuda
run cpu         JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= FFTJAX_CPU_DEVICES=1
# run cpu_sharded JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= FFTJAX_CPU_DEVICES="$SHARDS"


grep -h "Devices" "$OUT"/*.log | sort | uniq -c
cat "$OUT/wall_times.csv"
