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
exec sbatch "$@"
