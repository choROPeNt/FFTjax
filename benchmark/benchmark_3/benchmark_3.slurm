#!/bin/bash
# Benchmark 3 (TexGen weave elastic solves, 25^2 .. 700^2 grids) in one allocation:
#   gpu         every grid (<= GPU_MAX_VOXELS, if set), domain-decomposed over all
#               N GPUs of the allocation
#   cpu         small grids only (<= CPU_MAX_VOXELS), one CPU device
#   cpu_sharded the same small grids over CPU_SHARDS virtual CPU devices
# then tabulates solve time and device memory per run in scaling.csv.
# N is whatever --gres asks for:
#   slurm/submit.sh benchmark/benchmark_3/benchmark_3.slurm                  # 4 GPUs
#   slurm/submit.sh --gres=gpu:2 -c 12 benchmark/benchmark_3/benchmark_3.slurm
#   SOLVERS=ls_rotated CPU=0 slurm/submit.sh benchmark/benchmark_3/benchmark_3.slurm   # GPU only
#   GPU_MAX_VOXELS=1200000 slurm/submit.sh --gres=gpu:2 -c 12 --time=2:00:00 \
#       benchmark/benchmark_3/benchmark_3.slurm             # test: 2 GPUs, 25^2 .. 200^2
#SBATCH --job-name=fftjax_b3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=24
#SBATCH --mem-per-cpu=10G
#SBATCH --time=6:00:00
#SBATCH --output=out/fftjax_b3_%j.log

set -euo pipefail
source "$SLURM_SUBMIT_DIR/slurm/setup.sh"

DATA_DIR=${DATA_DIR:-data/benchmark_3}
SOLVERS=${SOLVERS:-all}
CPU=${CPU:-1}                          # 0: skip the CPU runs
# empty: every grid on the GPUs; e.g. 1200000 stops at 200x200x28 (a test run)
GPU_MAX_VOXELS=${GPU_MAX_VOXELS:-}
# 200x200x28 = 1.12M voxels: weave_n2_25 .. weave_n2_200
CPU_MAX_VOXELS=${CPU_MAX_VOXELS:-1200000}
# 5 divides 25, 50, 100, 150 and 200, so every small grid splits fully;
# well under the 24 cores, so the virtual devices never starve each other
CPU_SHARDS=${CPU_SHARDS:-5}
OUT=output/benchmark/benchmark_3/slurm_${SLURM_JOB_ID:-local}
mkdir -p "$OUT"

# the GPUs Slurm handed us, as listed in CUDA_VISIBLE_DEVICES
GPU_LIST=${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd,)}
IFS=, read -ra GPU_IDS <<< "$GPU_LIST"
N=${#GPU_IDS[@]}
gpu_args=()
[[ -n "$GPU_MAX_VOXELS" ]] && gpu_args=(--max-voxels "$GPU_MAX_VOXELS")
echo "GPUs: ${GPU_IDS[*]}  (N=$N, <= ${GPU_MAX_VOXELS:-all} voxels)   CPU runs: $CPU (<= $CPU_MAX_VOXELS voxels, $CPU_SHARDS shards)"

run() {   # run <label> <extra args> -- <env...>
    local label=$1; shift
    local args=()
    while [[ $1 != -- ]]; do args+=("$1"); shift; done; shift
    echo "===== $label: $* ${args[*]} ====="
    local t0=$SECONDS
    env "$@" python -u benchmark/benchmark_3/elastic_solve.py \
        --data-dir "$DATA_DIR" --solvers "$SOLVERS" --out "$OUT/$label" ${args[@]+"${args[@]}"} \
        > "$OUT/$label.log" 2>&1 || echo "$label FAILED (see $OUT/$label.log)"
    echo "$label,$((SECONDS - t0))" | tee -a "$OUT/wall_times.csv"
}

echo "label,wall_s" > "$OUT/wall_times.csv"

run "gpu$N" ${gpu_args[@]+"${gpu_args[@]}"} -- CUDA_VISIBLE_DEVICES="$GPU_LIST" JAX_PLATFORMS=cuda
if (( CPU )); then
    run cpu --max-voxels "$CPU_MAX_VOXELS" -- \
        JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= FFTJAX_CPU_DEVICES=1
    run cpu_sharded --max-voxels "$CPU_MAX_VOXELS" -- \
        JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= FFTJAX_CPU_DEVICES="$CPU_SHARDS"
fi

python - "$OUT" <<'EOF'
import csv, glob, json, os, sys
out = sys.argv[1]
rows = []
for f in sorted(glob.glob(f"{out}/*/results_*.json")):
    run = json.load(open(f))
    for r in run["results"]:
        rows.append({"run": os.path.basename(os.path.dirname(f)), "backend": run["backend"],
                     "devices": run["device_count"], "file": os.path.basename(r["path"]),
                     "solver": r["solver_label"], "n": "x".join(map(str, r["n"])),
                     "split": r["n_devices_pmap"], "jit_s": r["jit_time_s"], "solve_s": r["solve_time_s"],
                     "device_mb": r["problem_device_mb"], "converged": r["converged"]})
if rows:
    rows.sort(key=lambda r: (r["solver"], r["file"], r["run"]))
    with open(f"{out}/scaling.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(f"{r['solver']:<13} {r['n']:>12} {r['run']:<12} (split {r['split']})  "
              f"solve {r['solve_s']:8.2f} s  device {r['device_mb'] or 0:9.0f} MB")
    print(f"Written -> {out}/scaling.csv")
EOF
cat "$OUT/wall_times.csv"
