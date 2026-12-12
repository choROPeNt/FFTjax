#!/bin/bash
# Benchmark 3 (TexGen weave elastic solves, 25^2 .. 750^2 grids) GPU scaling:
# in one allocation of N GPUs, runs on 1, 2, 4, ... and N of them (a subset of
# CUDA_VISIBLE_DEVICES each), then tabulates solve time and device memory per
# device count in scaling.csv. N is whatever --gres asks for:
#   slurm/submit.sh benchmark/benchmark_3/benchmark_3.slurm                  # 4 GPUs
#   slurm/submit.sh --gres=gpu:2 -c 12 benchmark/benchmark_3/benchmark_3.slurm
#   SOLVERS=ls_rotated SWEEP=0 slurm/submit.sh benchmark/benchmark_3/benchmark_3.slurm   # N only
#SBATCH --job-name=fftjax_b3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=24
#SBATCH --mem-per-cpu=10G
#SBATCH --time=6:00:00
#SBATCH --output=fftjax_b3_%j.log

set -euo pipefail
source "$SLURM_SUBMIT_DIR/slurm/setup.sh"

DATA_DIR=${DATA_DIR:-data/benchmark_3}
SOLVERS=${SOLVERS:-all}
SWEEP=${SWEEP:-1}
OUT=output_/benchmark/benchmark_3/slurm_${SLURM_JOB_ID:-local}
mkdir -p "$OUT"

# the GPUs Slurm handed us, as listed in CUDA_VISIBLE_DEVICES
IFS=, read -ra GPU_IDS <<< "${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd,)}"
N=${#GPU_IDS[@]}
counts=()
if (( SWEEP )); then
    for ((d = 1; d < N; d *= 2)); do counts+=("$d"); done
fi
counts+=("$N")
echo "GPUs: ${GPU_IDS[*]}  ->  device counts: ${counts[*]}"

echo "devices,wall_s" > "$OUT/wall_times.csv"
for d in "${counts[@]}"; do
    ids=$(IFS=,; echo "${GPU_IDS[*]:0:d}")
    echo "===== $d GPU(s): CUDA_VISIBLE_DEVICES=$ids ====="
    t0=$SECONDS
    CUDA_VISIBLE_DEVICES=$ids JAX_PLATFORMS=cuda python -u benchmark/benchmark_3/elastic_solve.py \
        --data-dir "$DATA_DIR" --solvers "$SOLVERS" --out "$OUT/gpu$d" \
        > "$OUT/gpu$d.log" 2>&1 || echo "$d GPU(s) FAILED (see $OUT/gpu$d.log)"
    echo "$d,$((SECONDS - t0))" | tee -a "$OUT/wall_times.csv"
done

python - "$OUT" <<'EOF'
import csv, glob, json, os, sys
out = sys.argv[1]
rows = []
for f in sorted(glob.glob(f"{out}/gpu*/results_*.json")):
    run = json.load(open(f))
    for r in run["results"]:
        rows.append({"devices": run["device_count"], "file": os.path.basename(r["path"]),
                     "solver": r["solver_label"], "n": "x".join(map(str, r["n"])),
                     "split": r["n_devices_pmap"], "jit_s": r["jit_time_s"], "solve_s": r["solve_time_s"],
                     "device_mb": r["problem_device_mb"], "converged": r["converged"]})
if rows:
    rows.sort(key=lambda r: (r["solver"], r["file"], r["devices"]))
    with open(f"{out}/scaling.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(f"{r['solver']:<13} {r['n']:>12} {r['devices']:>2} GPU (split {r['split']})  "
              f"solve {r['solve_s']:8.2f} s  device {r['device_mb'] or 0:9.0f} MB")
    print(f"Written -> {out}/scaling.csv")
EOF
cat "$OUT/wall_times.csv"
