"""
Elastic-solve scaling: grid size x formulation x domain-decomposition device
count, on a fiber composite under macroscopic shear.

For each grid size, each formulation (``ls`` Lippmann-Schwinger rotated,
``disp`` displacement-based) runs on n_devices = 1, 2, 4, ... and is checked
against its 1-device result. Timed separately (ms):

- setup   : Green operator / frequency grid + C_field assembly
- compile : first solve (trace + XLA compile + run)
- run     : warm solve, mean over ``--repeats``

``speedup`` is run(1 device) / run(n devices). Each grid size runs in its own
subprocess, so running out of memory ends the sweep there and keeps the sizes
already done.

Geometry (``--rve``): ``random`` fiber packing (Catalanotti 2016, 8 voxels per
fiber radius; the grid is rounded up to the fiber lattice and to a multiple of
the largest device count) or the ``square``-packed 2-fiber cell (exactly N).
``--nz 0`` makes the grid a cube (nz = N).

Devices: the GPUs when JAX sees any, else FFTJAX_CPU_DEVICES virtual CPU
devices (default auto, or ``--cpu-devices``); virtual CPU devices share the
host's cores, so gains stay near 2-2.5x there.

Usage
-----
    python benchmark/benchmark_elastic_scaling.py                     # random 2-D, 64-512
    python benchmark/benchmark_elastic_scaling.py --grid-sizes 128 256 --formulations ls
    # docs Benchmark page (square cell, cubes, 1 device):
    python benchmark/benchmark_elastic_scaling.py --rve square --nz 0 --devices 1 \\
        --grid-sizes 16 24 32 48 64 96 128 --out "docs/static/data/{machine}/benchmark_elastic_scaling.json"

Writes ``--out`` (default output/benchmark/elastic_scaling/results_<date>.json;
``{machine}`` is replaced by this machine's slug, see utils.benchmarking):
one row per grid size with flat keys ``<label>_d<n_devices>_<field>`` (setup_ms,
compile_ms, run_ms, speedup, cg_iterations, max_rel_err_vs_1dev, ...);
``<label>_compile_ms`` / ``<label>_run_ms`` are the 1-device values (setup
included in compile).
"""
import argparse
import datetime
import json
import os
import subprocess
import sys
import time
from typing import Callable, TypeVar

T = TypeVar("T")
OOM_EXIT_CODE = 137
R_FIBER = 3.5e-3                      # mm
VOX_PER_R = 8
FORMULATIONS = {"ls": "lippmann_schwinger", "disp": "displacement"}

parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
parser.add_argument("--grid-sizes", type=int, nargs="+", default=[64, 128, 256, 512],
                    help="voxels per in-plane side (random: rounded up)")
parser.add_argument("--nz", type=int, default=1, help="voxels through the thickness; 0 = cube")
parser.add_argument("--rve", choices=("random", "square"), default="random")
parser.add_argument("--phi", type=float, default=0.5, help="fiber volume fraction")
parser.add_argument("--formulations", nargs="+", choices=tuple(FORMULATIONS), default=list(FORMULATIONS))
parser.add_argument("--devices", type=int, nargs="+", default=None,
                    help="device counts (default 1, 2, 4, ... up to all)")
parser.add_argument("--cpu-devices", type=int, default=None,
                    help="virtual CPU devices (default FFTJAX_CPU_DEVICES, else auto)")
parser.add_argument("--repeats", type=int, default=3)
parser.add_argument("--toler-lin", type=float, default=1e-6)
parser.add_argument("--maxiter_lin", type=int, default=2000)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", default=None)
parser.add_argument("--single", type=int, default=None, metavar="N", help=argparse.SUPPRESS)
args = parser.parse_args()

if args.cpu_devices is not None:
    os.environ["FFTJAX_CPU_DEVICES"] = str(args.cpu_devices)

sys.path.insert(0, "src")
import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

import jax
import jax.numpy as jnp
import numpy as np

from fftjax.generation.rve import make_random_composite_rve, make_square_composite_rve
from fftjax.materialmodels.assembly import assemble_C_field
from fftjax.materialmodels.elastic.isotropic import LinearElasticIsotropic
from fftjax.operators.fft_distributed import choose_device_count
from fftjax.utils.benchmarking import resolve_out
from fftjax.utils.devices import machine_name
from fftjax.problems.elastic import build_elastic_solver
from fftjax.solvers.elliptic.base import EllipticSolver
from fftjax.solvers.types import EllipticSolution

MATRIX = LinearElasticIsotropic(E=3.0e3, nu=0.35, name="epoxy matrix")
FIBER = LinearElasticIsotropic(E=70.0e3, nu=0.20, name="glass fiber")
MATERIALS = [MATRIX, FIBER]
EPS_BAR = jnp.array([[0.0, 1e-3, 0.0],
                     [1e-3, 0.0, 0.0],
                     [0.0, 0.0, 0.0]])


def device_counts() -> list[int]:
    available = jax.local_device_count()
    if args.devices:
        return sorted({d for d in args.devices if d <= available} | {1})
    return [d for d in (1, 2, 4, 8, 16, 32) if d <= available]


def make_rve(N: int):
    nz = N if args.nz == 0 else args.nz
    if args.rve == "square":
        phase_np, n, L, phi = make_square_composite_rve(
            phi=args.phi, r_fiber=R_FIBER, dx=1.0, N_min=N, nz=nz)   # dx >> L: N_min sets N
        n_fibers = 2
    else:
        phase_np, n, L, phi, centres = make_random_composite_rve(
            phi=args.phi, r_fiber=R_FIBER, dx=R_FIBER / VOX_PER_R, size_in_r=N / VOX_PER_R,
            nz=nz, seed=args.seed, grid_multiple=max(device_counts()))
        n_fibers = len(centres)
    return jnp.asarray(phase_np.reshape(-1)), tuple(int(v) for v in n), L, float(phi), n_fibers


def time_ms(fn: Callable[[], T]) -> tuple[float, T]:
    t0 = time.perf_counter()
    out = fn()
    return (time.perf_counter() - t0) * 1e3, out


def bench_one(n, L, phase, formulation: str,
              n_devices: int) -> tuple[EllipticSolution, float, float, float, float]:
    def setup() -> tuple[EllipticSolver, jax.Array]:
        solver = build_elastic_solver(formulation, n, L, MATERIALS, toler_lin=args.toler_lin,
                                      maxiter_lin=args.maxiter, n_devices=n_devices)
        return solver, jax.block_until_ready(assemble_C_field(MATERIALS, phase))

    def solve() -> EllipticSolution:
        sol = solver.solve(C_field, EPS_BAR)
        jax.block_until_ready(sol.flux)
        return sol

    setup_ms, (solver, C_field) = time_ms(setup)
    compile_ms, sol = time_ms(solve)
    runs = [time_ms(solve)[0] for _ in range(args.repeats)]
    return sol, setup_ms, compile_ms, float(np.mean(runs)), float(np.std(runs))


def bench(N: int) -> dict:
    phase, n, L, phi, n_fibers = make_rve(N)
    row = {"n": list(n), "elements": int(np.prod(n)), "volume_fraction": phi, "n_fibers": n_fibers}
    for label in args.formulations:
        ref: jax.Array | None = None
        t_ref = float("nan")
        for d in device_counts():
            sol, setup_ms, compile_ms, run_ms, run_std = bench_one(n, L, phase, FORMULATIONS[label], d)
            if ref is None:
                ref, t_ref = sol.flux, run_ms
                row[f"{label}_compile_ms"] = setup_ms + compile_ms
                row[f"{label}_run_ms"] = run_ms
                row[f"{label}_converged"] = bool(sol.converged)
            err = float(jnp.max(jnp.abs(sol.flux - ref)) / jnp.max(jnp.abs(ref)))
            fields = {
                "n_devices": choose_device_count(n, d), "setup_ms": setup_ms,
                "compile_ms": compile_ms, "run_ms": run_ms, "run_ms_std": run_std,
                "speedup": t_ref / run_ms, "cg_iterations": int(sol.status.iterations),
                "converged": bool(sol.converged), "max_rel_err_vs_1dev": err,
            }
            row.update({f"{label}_d{d}_{k}": v for k, v in fields.items()})
    return row


def run_single(N: int) -> None:
    """Worker (``--single N``): one grid size, one JSON line on stdout."""
    try:
        row = bench(N)
    except Exception as exc:
        msg = str(exc).upper()
        if isinstance(exc, MemoryError) or "RESOURCE_EXHAUSTED" in msg or "OUT OF MEMORY" in msg:
            print(f"N={N}: out of memory ({exc})", file=sys.stderr)
            sys.exit(OOM_EXIT_CODE)
        raise
    print(json.dumps(row))


def main() -> None:
    forward = [a for a in sys.argv[1:]]
    counts = device_counts()
    print(f"backend={jax.default_backend()}  devices={jax.local_device_count()}  "
          f"n_devices={counts}  rve={args.rve}  formulations={args.formulations}")
    print(f"{'grid':>15} {'fibers':>6} {'form':>4} {'n_dev':>5} {'setup_ms':>9} {'compile_ms':>10} "
          f"{'run_ms':>9} {'speedup':>7} {'iters':>5} {'rel_err':>8}")

    results = []
    for N in args.grid_sizes:
        proc = subprocess.run([sys.executable, __file__, *forward, "--single", str(N)],
                              capture_output=True, text=True)
        if proc.returncode != 0:
            reason = (f"killed by signal {-proc.returncode} (likely OOM)" if proc.returncode < 0 else
                      "out of memory" if proc.returncode == OOM_EXIT_CODE else
                      f"exited with code {proc.returncode}")
            print(f"N={N}: {reason} -- stopping, keeping {len(results)} size(s)")
            if proc.stderr.strip():
                print(proc.stderr.strip().splitlines()[-1])
            break
        row = json.loads(proc.stdout.strip().splitlines()[-1])
        results.append(row)
        grid = "x".join(map(str, row["n"]))
        for label in args.formulations:
            for d in counts:
                r = {k[len(f"{label}_d{d}_"):]: v for k, v in row.items() if k.startswith(f"{label}_d{d}_")}
                print(f"{grid:>15} {row['n_fibers']:>6} {label:>4} {r['n_devices']:>5} "
                      f"{r['setup_ms']:>9.0f} {r['compile_ms']:>10.0f} {r['run_ms']:>9.0f} "
                      f"{r['speedup']:>7.2f} {r['cg_iterations']:>5} {r['max_rel_err_vs_1dev']:>8.1e}")

    if not results:
        print("No grid size completed -- nothing written.")
        return
    today = datetime.date.today().isoformat()
    out = resolve_out(args.out or f"output/benchmark/elastic_scaling/results_{today}.json")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump({
            "generated": today, "machine": machine_name(), "backend": jax.default_backend(),
            "device": str(jax.devices()[0]),
            "local_devices": jax.local_device_count(), "n_devices_tested": counts,
            "material": {
                "matrix": {"name": MATRIX.name, "E": MATRIX.E, "nu": MATRIX.nu},
                "fiber": {"name": FIBER.name, "E": FIBER.E, "nu": FIBER.nu},
                "volume_fraction_target": args.phi,
                "geometry": ("random fiber packing (Catalanotti 2016)" if args.rve == "random"
                             else "quad_rve (square-packed 2-fibre)"),
            },
            "solver": {"toler_lin": args.toler_lin, "maxiter_lin": args.maxiter, "repeats": args.repeats,
                       "eps_bar": EPS_BAR.tolist(),
                       "formulations": {k: FORMULATIONS[k] for k in args.formulations}},
            "results": results,
        }, f, indent=2)
    print(f"\nWrote {len(results)} grid size(s) to {out}")


if __name__ == "__main__":
    if args.single is not None:
        run_single(args.single)
    else:
        main()
