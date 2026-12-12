#!/usr/bin/env bash
#
# Submit from the repo root: slurm/submit.sh slurm/run_sbatch.sh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:1
#SBATCH --gpus-per-task=1
#SBATCH -c 6
#SBATCH --mem-per-cpu=10G
#SBATCH -t 06:00:00
#SBATCH -J fftjax
#SBATCH -o slurm-%j.out

set -euo pipefail

source "$SLURM_SUBMIT_DIR/slurm/setup.sh"

# python benchmark/benchmark_3/elastic_solve_vtu.py

exit 0
