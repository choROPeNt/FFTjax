#!/usr/bin/env bash
# Benchmark-page data for this machine, written to docs/static/data/<machine>/
# and listed in docs/static/data/machines.json (the page's Machine selector):
#
#   1. benchmark_set_freq.json                 frequency grid + 3-D FFT (NumPy / JAX / FFTW3)
#   2. benchmark_elastic_scaling.json          elastic solve, square cell, n^3 cubes, 1..8 devices
#   3. benchmark_elastic_scaling_random2d.json elastic solve, random fiber RVE, 2-D, 1..8 devices
#
# Run benchmark/build_fftw.sh once first (else the FFTW columns are empty).
# Runs one after another, so the timings do not compete for cores; logs go to
# output/benchmark/logs/<machine>/. Sizes and OUT_DIR are overridable:
#
#   FREQ_SIZES="8 16 32 64 128 256" CUBE_SIZES="16 32 64" RANDOM_SIZES="128 256" \
#       bash benchmark/run_docs_benchmarks.sh
#
# WSL2: by default the VM gets half the host RAM and all cores; raise
# `memory=` in %UserProfile%\.wslconfig for the 512^3 FFT and 128^3 solves
# (a size that runs out of memory only ends that sweep). Virtual CPU devices:
# FFTJAX_CPU_DEVICES (default auto = largest power of two <= min(8, cores)).
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-$( [ -x .venv/bin/python ] && echo .venv/bin/python || echo python3 )}
FREQ_SIZES=${FREQ_SIZES:-"8 16 24 32 48 64 96 128 160 192 256 320 384 512"}
CUBE_SIZES=${CUBE_SIZES:-"16 24 32 48 64 96 128"}
RANDOM_SIZES=${RANDOM_SIZES:-"128 256 512 1024"}
OUT=${OUT_DIR:-'docs/static/data/{machine}'}

machine=$(PYTHONPATH=src "$PYTHON" -c \
    "import fftjax.utils.precision; from fftjax.utils.benchmarking import machine_slug, machine_label; print(machine_slug()); print(machine_label())")
slug=$(echo "$machine" | head -1)
echo "Machine: $(echo "$machine" | tail -1)  ->  docs/static/data/$slug/"
"$PYTHON" -c "import pyfftw" 2>/dev/null \
    || echo "pyFFTW not installed: FFTW columns stay empty (run benchmark/build_fftw.sh)"

log=output/benchmark/logs/$slug
mkdir -p "$log"
run() {
    local name=$1; shift
    echo "== $name  ($(date +%H:%M:%S))"
    "$PYTHON" "$@" 2>&1 | tee "$log/$name.log"
}

# shellcheck disable=SC2086  # the size lists are meant to split
run set_freq benchmark/benchmark_set_freq_sweep.py --grid-sizes $FREQ_SIZES \
    --out "$OUT/benchmark_set_freq.json"
# shellcheck disable=SC2086
run elastic_cube benchmark/benchmark_elastic_scaling.py --rve square --nz 0 --repeats 2 \
    --grid-sizes $CUBE_SIZES --out "$OUT/benchmark_elastic_scaling.json"
# shellcheck disable=SC2086
run elastic_random2d benchmark/benchmark_elastic_scaling.py --rve random --repeats 2 \
    --grid-sizes $RANDOM_SIZES --out "$OUT/benchmark_elastic_scaling_random2d.json"

echo
echo "Done. Commit docs/static/data/$slug/ and docs/static/data/machines.json."
