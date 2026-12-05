"""
Domain-decomposition scaling of one elastic solve on a random fiber RVE
(generation.rve.make_random_composite_rve): for each RVE size, solve_mechanics
runs with n_devices = 1, 2, 4, ... and is checked against the 1-device result.
Timed separately: setup (Green operator + C_field assembly, once per load
case) and the CG solve (warm, mean over ``--repeats``); speedup is on the solve.

The RVE grows at fixed resolution (``--vox-per-r`` voxels per fiber radius),
so a larger size means more fibers and more voxels. Nx, Ny are rounded up to a
multiple of the largest device count, so every count splits the grid evenly.

On CPU the devices are virtual (FFTJAX_CPU_DEVICES, default auto, or
``--cpu-devices``); they share the host's cores, so gains stay near 2-2.5x.
On GPU the visible GPUs are used.

Usage
-----
    python benchmark/benchmark_domain_decomposition.py
    python benchmark/benchmark_domain_decomposition.py --sizes 10 20 40 80 --cpu-devices 8

Writes output/benchmark/domain_decomposition/results_<date>.json.
"""
import argparse
import os
import sys

sys.path.insert(0, "src")

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
parser.add_argument("--sizes", type=float, nargs="+", default=[10, 20, 40],
                    help="RVE side lengths in fiber radii")
parser.add_argument("--vox-per-r", type=float, default=8.0, help="voxels per fiber radius")
parser.add_argument("--phi", type=float, default=0.55, help="fiber volume fraction")
parser.add_argument("--cpu-devices", type=int, default=None,
                    help="virtual CPU devices (default: FFTJAX_CPU_DEVICES, else auto; ignored on GPU)")
parser.add_argument("--repeats", type=int, default=3)
parser.add_argument("--toler", type=float, default=1e-6)
parser.add_argument("--maxiter", type=int, default=2000)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

if args.cpu_devices is not None:
    os.environ["FFTJAX_CPU_DEVICES"] = str(args.cpu_devices)

import utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

import datetime
import json
import time

import jax
import jax.numpy as jnp
import numpy as np

from generation.rve import make_random_composite_rve
from materialmodels.elastic.isotropic import LinearElasticIsotropic
from operators.fft_distributed import choose_device_count
from materialmodels.assembly import assemble_C_field
from problems.mechanics import build_elastic_solver

R_FIBER = 3.5e-3                     # carbon fiber radius [mm]
MATERIALS = [LinearElasticIsotropic(E=3.0e3, nu=0.35, name="epoxy"),
             LinearElasticIsotropic(E=230.0e3, nu=0.20, name="carbon (isotropic)")]
EPS_BAR = jnp.array([[0.0, 1e-3, 0.0],
                     [1e-3, 0.0, 0.0],
                     [0.0, 0.0, 0.0]])
OUT_DIR = "output/benchmark/domain_decomposition"


def bench(n, L, phase, n_devices):
    t0 = time.perf_counter()
    solver = build_elastic_solver("lippmann_schwinger", n, L, MATERIALS, toler_lin=args.toler,
                                  maxiter=args.maxiter, n_devices=n_devices)
    C_field = jax.block_until_ready(assemble_C_field(MATERIALS, phase, n=n, n_devices=n_devices))
    setup = time.perf_counter() - t0

    def solve():
        sol = solver.solve(C_field, EPS_BAR)
        jax.block_until_ready(sol.flux)
        return sol

    t0 = time.perf_counter()
    sol = solve()
    first = time.perf_counter() - t0
    runs = []
    for _ in range(args.repeats):
        t0 = time.perf_counter()
        sol = solve()
        runs.append(time.perf_counter() - t0)
    return sol, setup, first, float(np.mean(runs)), float(np.std(runs))


if __name__ == "__main__":
    available = jax.local_device_count()
    counts = [d for d in (1, 2, 4, 8, 16) if d <= available]
    print(f"backend={jax.default_backend()}  devices={available}  testing n_devices={counts}")
    print(f"{'size/r':>6} {'grid':>11} {'fibers':>6} {'n_dev':>5} {'setup_s':>8} {'first_s':>8} "
          f"{'solve_s':>8} {'speedup':>7} {'iters':>5} {'max_rel_err':>11}")

    results = []
    for size in args.sizes:
        phase_np, n, L, phi_act, centres = make_random_composite_rve(
            phi=args.phi, r_fiber=R_FIBER, dx=R_FIBER / args.vox_per_r, size_in_r=size,
            seed=args.seed, grid_multiple=counts[-1])
        phase = jnp.asarray(phase_np.reshape(-1))
        ref, t_ref = None, None
        for d in counts:
            used = choose_device_count(n, d)
            sol, setup, first, run, run_std = bench(n, L, phase, d)
            if ref is None:
                ref, t_ref = sol.flux, run
            err = float(jnp.max(jnp.abs(sol.flux - ref)) / jnp.max(jnp.abs(ref)))
            iters = int(sol.status.iterations)
            r = {"size_in_r": size, "grid": list(n), "voxels": int(np.prod(n)),
                 "n_fibers": len(centres), "phi": float(phi_act), "n_devices": used,
                 "setup_s": setup, "first_solve_s": first, "solve_s": run, "solve_s_std": run_std,
                 "speedup": t_ref / run, "cg_iterations": iters,
                 "converged": bool(sol.converged), "max_rel_err_vs_1dev": err}
            results.append(r)
            print(f"{size:>6g} {'x'.join(map(str, n[:2])):>11} {len(centres):>6} {used:>5} "
                  f"{setup:>8.2f} {first:>8.2f} {run:>8.2f} {r['speedup']:>7.2f} {iters:>5} {err:>11.1e}")

    today = datetime.date.today().isoformat()
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"results_{today}.json")
    with open(path, "w") as f:
        json.dump({"generated": today, "backend": jax.default_backend(),
                   "device": str(jax.devices()[0]), "devices": available,
                   "vox_per_r": args.vox_per_r, "r_fiber_mm": R_FIBER,
                   "materials": [repr(m) for m in MATERIALS], "eps_bar": EPS_BAR.tolist(),
                   "toler": args.toler, "repeats": args.repeats, "results": results},
                  f, indent=2)
    print(f"\nWrote {len(results)} results to {path}")
