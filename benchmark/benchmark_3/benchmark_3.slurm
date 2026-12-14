#!/bin/bash
# Benchmark 3 (TexGen weave elastic solves, 25^2 .. 700^2 grids) in one allocation.
# Each run solves the whole data set, one run after the other, GPUs first:
#   gpu1, gpu2, .. gpuN   every grid (<= GPU_MAX_VOXELS, if set) on n GPUs
#                         (GPU_COUNTS, default 1 2 .. N)
#   cpu1                  small grids only (<= CPU_MAX_VOXELS), one CPU device
#   cpu<k>, k = 1*C .. N*C  the same small grids over k virtual CPU devices, C the
#                         CPUs per GPU of the allocation (CPU_COUNTS, default 1 C 2C .. NC)
# then tabulates solve time, device memory and the speed-up over the same backend's
# 1-device run (speedup, efficiency = speedup / split) per run in scaling.csv.
# PAD=1 (default) pads Nx, Ny with homogenized isotropic bulk voxels up to a multiple
# of the run's device count, so every grid splits over all devices (gpu1, cpu1: no
# padding). PAD=0: a count that does not divide Nx and Ny falls back to the largest one
# that does (e.g. 12 devices on 200^2 -> 10). The split column says what a run used.
# N is whatever --gres asks for (submit.sh adds 6 CPUs per GPU):
#   slurm/submit.sh benchmark/benchmark_3/benchmark_3.slurm                  # 4 GPUs
#   slurm/submit.sh --gres=gpu:2 benchmark/benchmark_3/benchmark_3.slurm
#   SOLVERS=ls_rotated CPU=0 slurm/submit.sh benchmark/benchmark_3/benchmark_3.slurm   # GPU only
#   GPU_MAX_VOXELS=1200000 slurm/submit.sh --gres=gpu:2 --time=2:00:00 \
#       benchmark/benchmark_3/benchmark_3.slurm             # test: 1 and 2 GPUs, 25^2 .. 200^2
#   GPU_COUNTS="1 4" CPU_COUNTS="1 24" slurm/submit.sh benchmark/benchmark_3/benchmark_3.slurm
#SBATCH --job-name=fftjax_b3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=24
#SBATCH --mem-per-cpu=10G
#SBATCH --time=10:00:00
#SBATCH --output=out/fftjax_b3_%j.log

set -euo pipefail
source "$SLURM_SUBMIT_DIR/slurm/setup.sh"

DATA_DIR=${DATA_DIR:-data/benchmark_3}
SOLVERS=${SOLVERS:-all}
CPU=${CPU:-1}                          # 0: skip the CPU runs
PAD=${PAD:-1}                          # 1: pad grids to split over all devices
# solution fields (.h5/.xdmf, ParaView) of the GPU runs, grids up to this many
# voxels (default 200x200x28: ~0.2 GB per file); 0 writes none
WRITE_MAX_VOXELS=${WRITE_MAX_VOXELS:-1200000}
# empty: every grid on the GPUs; e.g. 1200000 stops at 200x200x28 (a test run)
GPU_MAX_VOXELS=${GPU_MAX_VOXELS:-}
# 200x200x28 = 1.12M voxels: weave_n2_25 .. weave_n2_200
CPU_MAX_VOXELS=${CPU_MAX_VOXELS:-1200000}
OUT=output/benchmark/benchmark_3/slurm_${SLURM_JOB_ID:-local}
mkdir -p "$OUT"

# the GPUs Slurm handed us, as listed in CUDA_VISIBLE_DEVICES
GPU_LIST=${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd,)}
IFS=, read -ra GPU_IDS <<< "$GPU_LIST"
N=${#GPU_IDS[@]}
# CPUs per GPU of this allocation (submit.sh gives 6 per GPU)
CPUS=${SLURM_CPUS_PER_TASK:-$(nproc)}
C=$(( N > 0 ? CPUS / N : CPUS )); (( C >= 1 )) || C=1
# scaling series: GPUs 1 .. N; CPU devices 1, then C, 2C .. NC (= all CPUs)
GPU_COUNTS=${GPU_COUNTS:-$(seq -s ' ' 1 "$N")}
CPU_COUNTS=${CPU_COUNTS:-1 $(for ((k = 1; k <= N; k++)); do echo -n "$((k * C)) "; done)}
pad_args=(); (( PAD )) && pad_args=(--pad)
gpu_args=(${pad_args[@]+"${pad_args[@]}"})
[[ -n "$GPU_MAX_VOXELS" ]] && gpu_args+=(--max-voxels "$GPU_MAX_VOXELS")
(( WRITE_MAX_VOXELS > 0 )) && gpu_args+=(--write-fields --write-max-voxels "$WRITE_MAX_VOXELS")
echo "GPUs: ${GPU_IDS[*]}  (N=$N) runs on $GPU_COUNTS GPUs, <= ${GPU_MAX_VOXELS:-all} voxels"
echo "CPUs: $CPUS ($C per GPU)  runs on $CPU_COUNTS CPU devices, <= $CPU_MAX_VOXELS voxels  (CPU=$CPU)"
echo "Padding: PAD=$PAD   solution fields: GPU runs, <= $WRITE_MAX_VOXELS voxels"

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

for n in $GPU_COUNTS; do
    (( n >= 1 && n <= N )) || { echo "skip gpu$n: only $N GPUs allocated"; continue; }
    ids=$(IFS=,; echo "${GPU_IDS[*]:0:n}")   # the first n allocated GPUs
    run "gpu$n" ${gpu_args[@]+"${gpu_args[@]}"} -- CUDA_VISIBLE_DEVICES="$ids" JAX_PLATFORMS=cuda
done
if (( CPU )); then
    for k in $CPU_COUNTS; do
        run "cpu$k" --max-voxels "$CPU_MAX_VOXELS" ${pad_args[@]+"${pad_args[@]}"} -- \
            JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= FFTJAX_CPU_DEVICES="$k"
    done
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
                     "solver": r["solver_label"], "n": "x".join(map(str, r.get("n_file", r["n"]))),
                     "n_solved": "x".join(map(str, r["n"])), "voxels": r["Nv"],
                     "split": r["n_devices_pmap"], "jit_s": r["jit_time_s"], "solve_s": r["solve_time_s"],
                     "device_mb": r["problem_device_mb"], "converged": r["converged"],
                     "E_eff_MPa": r["E_eff_MPa"]})   # original domain only (with --pad)
# speed-up over the same backend's 1-device run of the same (solver, grid):
# gpu1 for the GPU series, cpu1 for the CPU series. In voxels per second, so a
# padded grid (more voxels than the 1-device run solves) is not penalized.
base = {(r["backend"], r["solver"], r["file"]): r["solve_s"] / r["voxels"]
        for r in rows if r["devices"] == 1}
for r in rows:
    t1 = base.get((r["backend"], r["solver"], r["file"]))
    r["speedup"] = t1 * r["voxels"] / r["solve_s"] if t1 and r["solve_s"] else None
    r["efficiency"] = r["speedup"] / r["split"] if r["speedup"] else None
if rows:
    rows.sort(key=lambda r: (r["solver"], [int(v) for v in r["n"].split("x")], r["backend"] != "gpu", r["devices"]))   # GPU rows first
    with open(f"{out}/scaling.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(f"{r['solver']:<13} {r['n']:>12} {r['run']:<12} (split {r['split']}, {r['n_solved']:>12})  "
              f"solve {r['solve_s']:8.2f} s  device {r['device_mb'] or 0:9.0f} MB  "
              f"speed-up {r['speedup'] or float('nan'):5.2f}  eff. {r['efficiency'] or float('nan'):4.2f}")
    print(f"Written -> {out}/scaling.csv")
EOF
cat "$OUT/wall_times.csv"
