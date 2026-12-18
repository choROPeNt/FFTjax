#!/bin/bash
# Fine active-learning run: 480^2 grid, with cure, 6 initial + 6 acquired SVEs
# (estimated 7-9 h on a 10-core Mac CPU, not measured). The settings and their overrides
# (CURE, QOI, N_INIT, ITERS, OUT, ...) are those of spr_active_learning_run.slurm.
# If the time limit ends the job, submit it again: it continues where it stopped.
#   slurm/submit.sh scripts/paper/spr_active_learning_run_480.slurm
#SBATCH --job-name=fftjax_spr_480
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=out/fftjax_spr_480_%j.log

export GRID=480
source "$SLURM_SUBMIT_DIR/scripts/paper/spr_active_learning_run.slurm"
