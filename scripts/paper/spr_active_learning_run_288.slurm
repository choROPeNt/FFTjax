#!/bin/bash
# Coarse active-learning run: 288^2 grid, with cure, 6 initial + 6 acquired SVEs
# (about 2.2 h on a 10-core Mac CPU). The settings and their overrides
# (CURE, QOI, N_INIT, ITERS, OUT, ...) are those of spr_active_learning_run.slurm.
# If the time limit ends the job, submit it again: it continues where it stopped.
#   slurm/submit.sh scripts/paper/spr_active_learning_run_288.slurm
#SBATCH --job-name=fftjax_spr_288
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=8:00:00
#SBATCH --output=out/fftjax_spr_288_%j.log

export GRID=288
source "$SLURM_SUBMIT_DIR/scripts/paper/spr_active_learning_run.slurm"
