"""
Sweeps grid resolution on a fixed quad_rve (square-packed 2-fibre composite,
generation.rve.make_square_composite_rve) comparing FFTjax's elastic solver
formulations, both driven through problems.mechanics.solve_mechanics on the
identical fully strain-controlled BC:
- lippmann_schwinger -- reference-medium CG correction (Willot 'rotated' scheme)
- displacement        -- true heterogeneous tangent, no reference medium

"ls" (lippmann_schwinger, pure strain BC) automatically domain-decomposes
its FFT-heavy Gamma0 apply across jax.local_device_count() devices (see
operators.projection.Gamma0Operator) -- no separate solver config or
formulation needed for that, it's always on; on a single-device machine
(the common case) it's exactly the original single-device solve (see
test/test_problems_mechanics_distributed.py). Its "ls_n_devices" field in
the output reports how many it actually used. Only the Gamma0 apply is
decomposed so far, not C_field itself -- this doesn't (yet) change the
memory-scaling picture at N=512 the comment below describes; it hits the
same OOM ceiling until C_field is sharded too (see the dev_pmap branch's
project memory).

Glass fibre in an epoxy matrix (~23x stiffness contrast, same materials as
notebooks/mechanics/lin-elastic_strain.ipynb) under a prescribed macroscopic shear
strain, so both solvers' CG correction does real work rather than converging
trivially in one step.

Writes results to docs/static/data/benchmark_lin_elastic_solve.json for the
interactive Benchmark page (docs/docs/documentation/benchmark.mdx).

Grid sizes go up to 512 -- an isotropic N^3 grid (N_min=N, nz=N), so N=512 is
134M voxels; C_field alone is (3,3,3,3,Nv) float64, ~87GB at that size, well
beyond most machines, on top of whatever the CG solve itself needs. Each size
therefore runs in its own subprocess (--single below): if the OS OOM-kills a
subprocess (SIGKILL, uncatchable in-process) or it raises MemoryError/XLA
RESOURCE_EXHAUSTED, the parent sees a non-zero/negative return code, stops the
sweep there, and still writes out every size that completed before it -- one
grid size running out of memory doesn't lose the results already collected.

Usage
-----
    python benchmark/benchmark_lin_elastic_solve.py
    python benchmark/benchmark_lin_elastic_solve.py --grid-sizes 16 32 64 --maxiter 500 --out /tmp/out.json

Materials (matrix/fiber) and the macroscopic eps_bar aren't exposed as CLI
flags -- edit the MATRIX/FIBER/EPS_BAR constants below directly if a
different pairing or load case is needed; not natural fits for a flat flag.
"""
import sys
sys.path.insert(0, "src")

import argparse
import json
import os
import subprocess
import time
import datetime
from typing import cast

import utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)
import jax
import jax.numpy as jnp
import numpy as np

from generation.rve import make_square_composite_rve
from materialmodels.elastic.isotropic import LinearElasticIsotropic
from operators.fft_distributed import choose_device_count
from problems.mechanics import solve_mechanics
from problems.mechanics import MechanicsIncrement

GRID_SIZES = [16, 24, 32, 48, 64, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512]
OOM_EXIT_CODE = 137  # conventional 128 + SIGKILL(9), also used when we catch the error ourselves
PHI = 0.5           # target fibre volume fraction
R_FIBER = 0.005      # fibre radius [mm]
DX_COARSE = 1.0      # deliberately >> the RVE's side length, so N_min alone
                      # controls resolution (see make_square_composite_rve:
                      # N = max(N_min, ceil(L_side/dx)) -- a huge dx forces
                      # ceil(...) to 1, leaving N_min as the only lever)
TOLER_LIN = 1e-6
MAXITER = 2000
REPEATS = 3
OUT_PATH = "docs/static/data/benchmark_lin_elastic_solve.json"

MATRIX = LinearElasticIsotropic(E=3.0e3, nu=0.35, name="epoxy matrix")
FIBER = LinearElasticIsotropic(E=70.0e3, nu=0.20, name="glass fiber")
MATERIALS = [MATRIX, FIBER]
EPS_BAR = jnp.array([
    [0.0, 1.0e-3, 0.0],
    [1.0e-3, 0.0, 0.0],
    [0.0, 0.0, 0.0],
])

# (label, formulation, scheme) -- scheme is ignored by solve_mechanics unless
# formulation == "lippmann_schwinger", so it's harmless to pass either way.
SOLVER_FORMULATIONS: list[tuple[str, str, str]] = [
    ("ls",   "lippmann_schwinger", "rotated"),
    ("disp", "displacement",       "rotated"),
]


def _solve_one(n, L, phase, formulation: str, scheme: str) -> MechanicsIncrement:
    """One solve_mechanics call -- solve_mechanics always wraps its result in
    list[IncrementResult] (stepping="single" always gives exactly one)."""
    results = solve_mechanics(
        n, L, phase, MATERIALS, EPS_BAR, formulation=formulation, scheme=scheme,
        toler_lin=TOLER_LIN, maxiter=MAXITER,
    )
    return cast(MechanicsIncrement, results[0].solution)


def bench(N, repeats=None):
    repeats = REPEATS if repeats is None else repeats
    phase_np, n, L, phi_act = make_square_composite_rve(
        phi=PHI, r_fiber=R_FIBER, dx=DX_COARSE, N_min=N, nz=N,
    )
    Nv = int(np.prod(n))
    phase = jnp.array(phase_np.reshape(-1))

    out = {"n": list(n), "elements": Nv, "volume_fraction": phi_act}

    for label, formulation, scheme in SOLVER_FORMULATIONS:
        # first call: trace + compile + run
        t0 = time.perf_counter()
        sol = _solve_one(n, L, phase, formulation, scheme)
        sol.eps.block_until_ready()
        compile_ms = (time.perf_counter() - t0) * 1000.0
        converged = bool(sol.converged)

        # steady-state: already compiled
        t0 = time.perf_counter()
        for _ in range(repeats):
            _solve_one(n, L, phase, formulation, scheme).eps.block_until_ready()
        run_ms = (time.perf_counter() - t0) * 1000.0 / repeats

        out[f"{label}_compile_ms"] = compile_ms
        out[f"{label}_run_ms"] = run_ms
        out[f"{label}_converged"] = converged
        if formulation == "lippmann_schwinger":
            out[f"{label}_n_devices"] = choose_device_count(n)

    return out


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, MemoryError):
        return True
    msg = str(exc).upper()
    return "RESOURCE_EXHAUSTED" in msg or "OUT OF MEMORY" in msg


def _run_single(N: int) -> None:
    """
    Worker mode (``--single N``): run ``bench`` for exactly one grid size and
    print the result as one JSON line on stdout. Run in its own subprocess by
    ``main`` so a crash/OOM here only ends this one grid size, not the whole
    sweep. Reads module globals directly (PHI/TOLER_LIN/etc.) -- __main__ has
    already applied any CLI overrides to them in this same (sub)process.
    """
    try:
        r = bench(N)
    except Exception as exc:
        if _is_oom_error(exc):
            print(f"N={N}: out of memory ({exc})", file=sys.stderr)
            sys.exit(OOM_EXIT_CODE)
        raise
    print(json.dumps(r))


def main(forward_args: list[str]) -> None:
    """``forward_args``: the CLI flags (minus --single) to re-pass to each
    worker subprocess, so it sees the same overrides this process resolved."""
    results = []
    for N in GRID_SIZES:
        proc = subprocess.run(
            [sys.executable, __file__, "--single", str(N), *forward_args],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            if proc.returncode < 0:
                reason = f"killed by signal {-proc.returncode} (likely OS OOM-kill)"
            elif proc.returncode == OOM_EXIT_CODE:
                reason = "out of memory"
            else:
                reason = f"exited with code {proc.returncode}"
            print(f"\nn={N:>4}: {reason} -- stopping sweep, keeping "
                  f"{len(results)} completed size(s)")
            if proc.stderr.strip():
                print(proc.stderr.strip().splitlines()[-1])
            break

        r = json.loads(proc.stdout)
        results.append(r)
        per_label = "  |  ".join(
            f"{label}: converged={r[f'{label}_converged']}  "
            f"compile={r[f'{label}_compile_ms']:8.1f}ms  run={r[f'{label}_run_ms']:8.1f}ms"
            for label, _, _ in SOLVER_FORMULATIONS
        )
        print(f"n={N:>4}  Vf={r['volume_fraction']:.3f}  {per_label}")

    if not results:
        print("No grid size completed -- nothing written.")
        return

    payload = {
        "generated": datetime.date.today().isoformat(),
        "backend": jax.default_backend(),
        "device": str(jax.devices()[0]),
        "ndim": 3,
        "material": {
            "matrix": {"name": MATRIX.name, "E": MATRIX.E, "nu": MATRIX.nu},
            "fiber": {"name": FIBER.name, "E": FIBER.E, "nu": FIBER.nu},
            "volume_fraction_target": PHI,
            "geometry": "quad_rve (square-packed 2-fibre)",
        },
        "solver": {
            "toler_lin": TOLER_LIN,
            "maxiter": MAXITER,
            "eps_bar": EPS_BAR.tolist(),
            "formulations": {label: formulation for label, formulation, _ in SOLVER_FORMULATIONS},
        },
        "results": results,
    }

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nWrote {len(results)} results to {OUT_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid-sizes", type=int, nargs="+", default=GRID_SIZES)
    parser.add_argument("--phi", type=float, default=PHI)
    parser.add_argument("--r-fiber", type=float, default=R_FIBER)
    parser.add_argument("--dx-coarse", type=float, default=DX_COARSE)
    parser.add_argument("--toler-lin", type=float, default=TOLER_LIN)
    parser.add_argument("--maxiter", type=int, default=MAXITER)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--out", default=OUT_PATH)
    parser.add_argument("--single", type=int, default=None, metavar="N",
                         help="internal: run one grid size in a worker subprocess")
    args = parser.parse_args()

    GRID_SIZES = args.grid_sizes
    PHI        = args.phi
    R_FIBER    = args.r_fiber
    DX_COARSE  = args.dx_coarse
    TOLER_LIN  = args.toler_lin
    MAXITER    = args.maxiter
    REPEATS    = args.repeats
    OUT_PATH   = args.out

    if args.single is not None:
        _run_single(args.single)
    else:
        main([
            "--phi", str(PHI), "--r-fiber", str(R_FIBER), "--dx-coarse", str(DX_COARSE),
            "--toler-lin", str(TOLER_LIN), "--maxiter", str(MAXITER),
            "--repeats", str(REPEATS), "--out", OUT_PATH,
        ])
