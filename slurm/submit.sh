#!/usr/bin/env bash
# sbatch with SBATCH_ACCOUNT / SBATCH_PARTITION (and the rest of the repo-root
# .env) exported; #SBATCH lines can't read .env themselves. Submits from the
# repo root, which the job scripts' slurm/setup.sh relies on, and creates out/:
# every job writes its Slurm log there (#SBATCH --output=out/...), and sbatch
# cannot create the folder itself -- the job fails without it.
#   slurm/submit.sh [sbatch options] benchmark/benchmark_4/benchmark_4.slurm
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[[ -f "$root/.env" ]] || { echo "Missing $root/.env -- copy .env.example and set SBATCH_ACCOUNT" >&2; exit 1; }
set -a; source "$root/.env"; set +a
: "${SBATCH_ACCOUNT:?Set SBATCH_ACCOUNT in $root/.env}"
cd "$root"
mkdir -p out

# CPUs follow the GPUs: a --gres=gpu:N (or --gpus=N) on the command line gets
# --cpus-per-task=N*CPUS_PER_GPU (default 6, settable in .env), unless -c /
# --cpus-per-task / --cpus-per-gpu is given too. Without either, the job script's #SBATCH lines
# hold, and they already pair the two (e.g. gpu:4 with 24 CPUs).
n_gpus="" has_cpus=0 prev=""
for a in "$@"; do
    case "$prev|$a" in
        *"|--gres=gpu:"*) n_gpus=${a##*:} ;;
        "--gres|gpu:"*)   n_gpus=${a##*:} ;;
        *"|--gpus="*)     n_gpus=${a#--gpus=} ;;
        "--gpus|"*)       n_gpus=$a ;;
        *"|-c"*|*"|--cpus-per-"*) has_cpus=1 ;;   # -c, --cpus-per-task/-gpu
    esac
    prev=$a
done
extra=()
if [[ $n_gpus =~ ^[0-9]+$ ]] && (( ! has_cpus )); then
    extra=(--cpus-per-task=$((n_gpus * ${CPUS_PER_GPU:-6})))
    echo "submit.sh: $n_gpus GPU(s) -> ${extra[0]}"
fi
# BIND=1: only cores on the GPUs' NUMA node (--gres-flags=enforce-binding), so XLA can
# pin its threads there (no hwloc_set_cpubind() error); may queue longer.
if [[ ${BIND:-0} == 1 ]]; then
    extra+=(--gres-flags=enforce-binding)
    echo "submit.sh: BIND=1 -> --gres-flags=enforce-binding"
fi
exec sbatch ${extra[@]+"${extra[@]}"} "$@"
