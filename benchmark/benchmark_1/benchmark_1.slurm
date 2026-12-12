#!/bin/bash
# Benchmark 1 (single edge notch PFF) three ways in one allocation:
# CPU single device, CPU sharded over virtual devices, GPU.
#   sbatch benchmark/benchmark_1/benchmark_1.slurm
#   LOADING=tension SOLVERS=ls_rotated sbatch benchmark/benchmark_1/benchmark_1.slurm
#SBATCH --job-name=fftjax_b1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=6:00:00
#SBATCH --output=fftjax_b1_%j.log
##SBATCH --partition=gpu          # cluster specific
##SBATCH --account=<project>      # cluster specific

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"

# ── environment: adapt to the cluster ──
# module load CUDA/12.4
source .venv/bin/activate

LOADING=${LOADING:-both}
SOLVERS=${SOLVERS:-all}
# 250^2 grid: 250 is divisible by 2 and 5 only, so 5 devices is the best split of 6 CPUs
SHARDS=${SHARDS:-5}
OUT=output_/benchmark/benchmark_1/slurm_${SLURM_JOB_ID:-local}
mkdir -p "$OUT"

run() {   # run <label> <env...>
    local label=$1; shift
    echo "===== $label: $* ====="
    local t0=$SECONDS
    env "$@" python -u benchmark/benchmark_1/pff_single_notch.py \
        --loading "$LOADING" --solvers "$SOLVERS" --out "$OUT/$label" \
        > "$OUT/$label.log" 2>&1 || echo "$label FAILED (see $OUT/$label.log)"
    echo "$label,$((SECONDS - t0))" | tee -a "$OUT/wall_times.csv"
}

echo "label,wall_s" > "$OUT/wall_times.csv"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

run cpu         JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= FFTJAX_CPU_DEVICES=1
run cpu_sharded JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= FFTJAX_CPU_DEVICES="$SHARDS"
run gpu         JAX_PLATFORMS=cuda

grep -h "Devices" "$OUT"/*.log
cat "$OUT/wall_times.csv"
