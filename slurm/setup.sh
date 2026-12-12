# Sourced by the job scripts: repo root, cluster modules, venv (VENV_PATH from .env).
cd "${SLURM_SUBMIT_DIR:?run under Slurm, submitted with slurm/submit.sh}"
ml release/2026 GCC/14.3.0 Python/3.13.5 OpenMPI/5.0.8 CUDA/13.2.0
source "${VENV_PATH:-.venv}/bin/activate"
echo "Host: $(hostname)  Project: $(pwd)  Python: $(command -v python)"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
