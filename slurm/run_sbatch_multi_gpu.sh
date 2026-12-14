#!/usr/bin/env bash
#
# Real multi-GPU run of the pmap domain-decomposition work (operators/
# fft_distributed.py, Gamma0Operator/solve_lippmann_schwinger/solve_elastic's
# n_devices auto-detection, cg_solve_pmap) -- exercises it on ACTUAL GPUs,
# not the XLA_FLAGS-simulated device count used for local development (see
# test/test_operators_fft_distributed.py's own docstring for that pattern).
#
# Submit from the repo root: slurm/submit.sh slurm/run_sbatch_multi_gpu.sh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:2
#SBATCH --gpus-per-task=2
#SBATCH -c 12
#SBATCH --mem-per-cpu=4G
#SBATCH -t 01:00:00
#SBATCH -J fftjax-multigpu
#SBATCH -o out/slurm-multigpu-%j.out

set -euo pipefail

source "$SLURM_SUBMIT_DIR/slurm/setup.sh"

# The distributed test files size their own synthetic grid and skip-guard
# from DEVICES (same env var they use for local XLA_FLAGS-simulated
# testing) -- on real GPU hardware, the XLA_FLAGS CPU-device-count trick
# those files also set is simply ignored (that flag only affects the "host"
# CPU platform), so jax.local_device_count() reports the real 2 GPUs
# regardless; DEVICES=2 here only makes each test's own bookkeeping
# match the real allocation.
export DEVICES=2

echo '--- jax device visibility ---'
python -c "
import sys; sys.path.insert(0, 'src')
import utils.precision  # noqa: F401
import jax
print('backend:', jax.default_backend())
print('devices:', jax.devices())
print('local_device_count:', jax.local_device_count())
"

# echo '--- distributed correctness suite (real 2-GPU run) ---'
# python -m pytest \
#     test/test_operators_fft_distributed.py \
#     test/test_operators_projection_distributed.py \
#     test/test_problems_elastic_distributed.py \
#     test/test_problems_mechanics_nonlinear_distributed.py \
#     test/test_solvers_elliptic_scalar_distributed.py \
#     test/test_solvers_krylov_cg_sharded.py \
#     -v

# Uncomment to also benchmark real geometry with n_devices auto-detecting
# the 2 GPUs above (needs --data-dir pointing at .vtu data on this node):
python benchmark/benchmark_3/elastic_solve.py --data-dir data/benchmark_3_

exit 0
