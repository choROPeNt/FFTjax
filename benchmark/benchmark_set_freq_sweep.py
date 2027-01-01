"""
Grid-size sweep of the two FFT building blocks of every spectral solver, by
implementation:

1. frequency grid (operators.green.build_freq_grid): NumPy, JAX eager, JAX JIT
2. 3-D FFT (``fftn`` of an n^3 complex128 field, the per-iteration cost of
   the CG solvers): NumPy (pocketfft, 1 thread), JAX eager, JAX JIT (XLA CPU
   / cuFFT), FFTW3 via pyFFTW with 1 thread and with all cores

JIT compile and FFTW planning (FFTW_MEASURE) are timed separately from the
run. Runs repeat until ``--min-time`` seconds (at least 3, at most
``--repeats``). Each size runs in its own subprocess, so running out of
memory ends the sweep there and keeps the sizes already done.

FFTW needs pyFFTW (extra ``benchmark``); without it the FFTW columns are
skipped. The pip wheel's FFTW has no SIMD on Apple Silicon (~8x slower), and
neither has Homebrew's; for a fair number build FFTW with NEON (double
precision NEON needs the aarch64 host triplet) and pyFFTW against it:

    ./configure --build=aarch64-apple-darwin --host=aarch64-apple-darwin \
        --prefix=$PREFIX --enable-shared --enable-threads --enable-neon CFLAGS="-O3 -mcpu=apple-m1"
    make -j && make install          # once more with --enable-single
    PYFFTW_INCLUDE=$PREFIX/include PYFFTW_LIB_DIR=$PREFIX/lib LDFLAGS="-Wl,-rpath,$PREFIX/lib" \
        pip install --force-reinstall --no-binary pyfftw pyfftw

Writes docs/static/data/<machine>/benchmark_set_freq.json for the Benchmark
page (docs/docs/documentation/benchmark.mdx; ``{machine}`` in ``--out`` is
this machine's slug, see utils.benchmarking).

Usage
-----
    python benchmark/benchmark_set_freq_sweep.py
    python benchmark/benchmark_set_freq_sweep.py --grid-sizes 16 32 64 --out /tmp/out.json
"""
import sys
sys.path.insert(0, "src")

import argparse
import datetime
import json
import os
import subprocess
import time
from functools import partial
from typing import Any

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)
import jax
import jax.numpy as jnp
import numpy as np

from fftjax.operators.green import build_freq_grid
from fftjax.utils.benchmarking import resolve_out
from fftjax.utils.devices import machine_name

try:
    import pyfftw
except ImportError:
    pyfftw = None

GRID_SIZES = [8, 16, 24, 32, 48, 64, 96, 128, 160, 192, 256, 320, 384, 512]
L = (1.0, 1.0, 1.0)
OUT_PATH = "docs/static/data/{machine}/benchmark_set_freq.json"
OOM_EXIT_CODE = 137
THREADS = os.cpu_count() or 1

build_freq_grid_jit = jax.jit(partial(build_freq_grid, full=True), static_argnames=("n", "L"))
fftn_jit = jax.jit(jnp.fft.fftn)


def fftw_build() -> str:
    """'wheel' (bundled FFTW, no SIMD on arm64) or the linked FFTW library directory."""
    assert pyfftw is not None
    so = next(p for p in os.listdir(os.path.dirname(pyfftw.__file__)) if p.endswith(".so"))
    links = subprocess.run(["otool", "-L", os.path.join(os.path.dirname(pyfftw.__file__), so)],
                           capture_output=True, text=True).stdout if sys.platform == "darwin" else ""
    if "@loader_path/.dylibs" in links or os.path.isdir(os.path.join(os.path.dirname(pyfftw.__file__), ".dylibs")):
        return "wheel FFTW"
    lib = next((line.split()[0] for line in links.splitlines() if "libfftw3." in line), None)
    if lib is None:
        return "system FFTW"
    prefix = os.path.dirname(os.path.dirname(lib))     # no home path in published results
    return f"FFTW from .../{os.path.basename(os.path.dirname(prefix))}/{os.path.basename(prefix)}"


def set_freq_np(n, L):
    """NumPy equivalent of build_freq_grid (full spectrum, angular frequencies)."""
    freqs = [np.fft.fftfreq(ni, d=Li / ni) * 2.0 * np.pi for ni, Li in zip(n, L)]
    grids = np.meshgrid(*freqs, indexing="ij")
    return np.stack([g.ravel() for g in grids])


def time_ms(fn, sync=None) -> tuple[float, Any]:
    """Mean ms per call: >= 3 calls, until args.min_time s or args.repeats calls."""
    times, out = [], None
    while len(times) < 3 or (sum(times) < args.min_time and len(times) < args.repeats):
        t0 = time.perf_counter()
        out = fn()
        if sync is not None:
            sync(out)
        times.append(time.perf_counter() - t0)
    return float(np.mean(times)) * 1e3, out


def once_ms(fn, sync=None) -> tuple[float, Any]:
    t0 = time.perf_counter()
    out = fn()
    if sync is not None:
        sync(out)
    return (time.perf_counter() - t0) * 1e3, out


def ready(x):
    return x.block_until_ready()


def bench_freq(n) -> dict:
    np_ms, ref = time_ms(lambda: set_freq_np(n, L))
    eager_ms, _ = time_ms(lambda: build_freq_grid(n, L, full=True), ready)
    compile_ms, _ = once_ms(lambda: build_freq_grid_jit(n, L), ready)
    jit_ms, out = time_ms(lambda: build_freq_grid_jit(n, L), ready)
    return {"numpy_ms": np_ms, "jax_eager_ms": eager_ms, "jax_jit_compile_ms": compile_ms,
            "jax_jit_run_ms": jit_ms, "max_abs_diff": float(np.max(np.abs(np.asarray(out) - ref)))}


def bench_fft(n) -> dict:
    rng = np.random.default_rng(0)
    x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex128)
    row = {}
    row["fft_numpy_ms"], ref = time_ms(lambda: np.fft.fftn(x))
    scale = float(np.max(np.abs(ref)))

    xj = jax.device_put(x)
    row["fft_jax_eager_ms"], _ = time_ms(lambda: jnp.fft.fftn(xj), ready)
    row["fft_jax_jit_compile_ms"], _ = once_ms(lambda: fftn_jit(xj), ready)
    row["fft_jax_jit_run_ms"], out = time_ms(lambda: fftn_jit(xj), ready)
    row["fft_jax_rel_err"] = float(np.max(np.abs(np.asarray(out) - ref))) / scale
    del xj, out

    if pyfftw is not None:
        fftw = pyfftw
        for tag, threads in (("fftw_1t", 1), ("fftw_mt", THREADS)):
            a = fftw.empty_aligned(n, dtype="complex128")
            a[:] = x
            row[f"fft_{tag}_plan_ms"], plan = once_ms(lambda: fftw.builders.fftn(
                a, threads=threads, planner_effort="FFTW_MEASURE", overwrite_input=False))
            a[:] = x                  # FFTW_MEASURE may overwrite the input while planning
            row[f"fft_{tag}_run_ms"], out = time_ms(plan)
            row[f"fft_{tag}_rel_err"] = float(np.max(np.abs(out - ref))) / scale
            del a, plan, out
    return row


def run_single(N: int) -> None:
    """Worker (``--single N``): one grid size, one JSON line on stdout."""
    n = (N, N, N)
    try:
        row = {"n": list(n), "elements": N ** 3, **bench_freq(n), **bench_fft(n)}
    except Exception as exc:
        msg = str(exc).upper()
        if isinstance(exc, MemoryError) or "RESOURCE_EXHAUSTED" in msg or "OUT OF MEMORY" in msg:
            print(f"n={N}: out of memory ({exc})", file=sys.stderr)
            sys.exit(OOM_EXIT_CODE)
        raise
    print(json.dumps(row))


def main(forward: list[str]) -> None:
    print(f"backend={jax.default_backend()}  device={jax.devices()[0]}  "
          f"fftw={fftw_build() if pyfftw else 'not installed'}  threads={THREADS}")
    print(f"{'n':>4}  {'freq np':>8} {'jit':>8} | {'fft np':>9} {'jax jit':>9} "
          f"{'fftw 1t':>9} {'fftw mt':>9}   [ms]")
    results = []
    for N in args.grid_sizes:
        proc = subprocess.run([sys.executable, __file__, *forward, "--single", str(N)],
                              capture_output=True, text=True)
        if proc.returncode != 0:
            reason = (f"killed by signal {-proc.returncode} (likely OOM)" if proc.returncode < 0 else
                      "out of memory" if proc.returncode == OOM_EXIT_CODE else
                      f"exited with code {proc.returncode}")
            print(f"n={N}: {reason} -- stopping, keeping {len(results)} size(s)")
            if proc.stderr.strip():
                print(proc.stderr.strip().splitlines()[-1])
            break
        r = json.loads(proc.stdout.strip().splitlines()[-1])
        results.append(r)
        print(f"{N:>4}  {r['numpy_ms']:>8.2f} {r['jax_jit_run_ms']:>8.2f} | {r['fft_numpy_ms']:>9.2f} "
              f"{r['fft_jax_jit_run_ms']:>9.2f} {r.get('fft_fftw_1t_run_ms', float('nan')):>9.2f} "
              f"{r.get('fft_fftw_mt_run_ms', float('nan')):>9.2f}")

    if not results:
        print("No grid size completed -- nothing written.")
        return
    out = resolve_out(args.out)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump({
            "generated": datetime.date.today().isoformat(), "machine": machine_name(),
            "backend": jax.default_backend(),
            "device": str(jax.devices()[0]), "ndim": 3, "fft_dtype": "complex128",
            "fftw": f"pyfftw {pyfftw.__version__}, FFTW_MEASURE, {fftw_build()}" if pyfftw else None,
            "fftw_threads_mt": THREADS, "numpy": np.__version__, "jax": jax.__version__,
            "results": results,
        }, f, indent=2)
    print(f"\nWrote {len(results)} results to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid-sizes", type=int, nargs="+", default=GRID_SIZES)
    parser.add_argument("--repeats", type=int, default=30, help="max calls per timing")
    parser.add_argument("--min-time", type=float, default=1.0, help="seconds per timing (>= 3 calls)")
    parser.add_argument("--out", default=OUT_PATH)
    parser.add_argument("--single", type=int, default=None, metavar="N", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.single is not None:
        run_single(args.single)
    else:
        main([a for a in sys.argv[1:]])
