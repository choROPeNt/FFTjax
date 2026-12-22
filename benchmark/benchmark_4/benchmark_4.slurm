#!/bin/bash
# Benchmark 4 (single edge notch PFF) three ways in one allocation:
# CPU single device, CPU sharded over virtual devices, GPU. At the end
# collect_table.py merges them into $OUT/t_wall.csv and $OUT/t_wall.tex
# (per solver: t_wall GPU / CPU / CPU-DD, peak stress, strain at peak).
#   slurm/submit.sh benchmark/benchmark_4/benchmark_4.slurm
#   LOADING=tension SOLVERS=ls_rotated slurm/submit.sh benchmark/benchmark_4/benchmark_4.slurm
#   TOLER_LIN=1e-6 TOLER_HELM=1e-6 slurm/submit.sh benchmark/benchmark_4/benchmark_4.slurm
# Fields (.h5/.xdmf) are not written by default, only the history and summary CSVs:
#   WRITE_FIELDS=last slurm/submit.sh benchmark/benchmark_4/benchmark_4.slurm   # final state only
#   WRITE_FIELDS=all  slurm/submit.sh benchmark/benchmark_4/benchmark_4.slurm   # every load step
#SBATCH --job-name=fftjax_b4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=6:00:00
#SBATCH --output=out/fftjax_b4_%j.log

set -euo pipefail
source "$SLURM_SUBMIT_DIR/slurm/setup.sh"

LOADING=${LOADING:-both}
SOLVERS=${SOLVERS:-all}
# inner CG tolerances (mechanics, damage); empty = the script defaults
TOLER_LIN=${TOLER_LIN:-}
TOLER_HELM=${TOLER_HELM:-}
# 250^2 grid: 250 is divisible by 2 and 5 only, so 5 devices is the best split of 6 CPUs
SHARDS=${SHARDS:-5}
OUT=output/benchmark/benchmark_4/slurm_${SLURM_JOB_ID:-local}
mkdir -p "$OUT"
extra=()
[[ -n "$TOLER_LIN" ]] && extra+=(--toler-lin "$TOLER_LIN")
[[ -n "$TOLER_HELM" ]] && extra+=(--toler-helm "$TOLER_HELM")
case ${WRITE_FIELDS:-none} in
    none) ;;
    last) extra+=(--write-fields --write-every 1000000) ;;
    all)  extra+=(--write-fields) ;;
    *)    echo "WRITE_FIELDS must be none, last or all" >&2; exit 1 ;;
esac

run() {   # run <label> <env...>
    local label=$1; shift
    echo "===== $label: $* ====="
    local t0=$SECONDS
    env "$@" python -u benchmark/benchmark_4/pff_single_notch.py \
        --loading "$LOADING" --solvers "$SOLVERS" --out "$OUT/$label" ${extra[@]+"${extra[@]}"} \
        > "$OUT/$label.log" 2>&1 || echo "$label FAILED (see $OUT/$label.log)"
    echo "$label,$((SECONDS - t0))" | tee -a "$OUT/wall_times.csv"
}

echo "label,wall_s" > "$OUT/wall_times.csv"

run gpu         JAX_PLATFORMS=cuda
run cpu         JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= FFTJAX_CPU_DEVICES=1
# run cpu_sharded JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= FFTJAX_CPU_DEVICES="$SHARDS"


grep -h "Devices\|Tolerances" "$OUT"/*.log || true
cat "$OUT/wall_times.csv"
python benchmark/benchmark_4/collect_table.py "$OUT" || echo "collect_table FAILED"
