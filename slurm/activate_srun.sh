#!/usr/bin/env bash
# Interactive GPU shell; account and partition from the repo-root .env.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[[ -f "$root/.env" ]] || { echo "Missing $root/.env -- copy .env.example and set SBATCH_ACCOUNT" >&2; exit 1; }
set -a; source "$root/.env"; set +a
: "${SBATCH_ACCOUNT:?Set SBATCH_ACCOUNT in $root/.env}"
cd "$root"

# BIND=1: only cores on the GPU's NUMA node (--gres-flags=enforce-binding), so XLA can
# pin its threads there (no hwloc_set_cpubind() error); may queue longer.
bind=(); [[ ${BIND:-0} == 1 ]] && bind=(--gres-flags=enforce-binding)

srun ${bind[@]+"${bind[@]}"} \
  -p "${SBATCH_PARTITION:-capella}" \
  -N "${NODES:-1}" \
  -n "${NTASKS:-1}" \
  --gres="gpu:${GPUS:-1}" \
  --gpus-per-task="${GPUS:-1}" \
  -c "${CPUS:-6}" \
  --mem-per-cpu="${MEM_PER_CPU:-10G}" \
  -t "${TIME:-06:00:00}" \
  --account="$SBATCH_ACCOUNT" \
  --pty bash -lc "source slurm/setup.sh && exec bash -i"
