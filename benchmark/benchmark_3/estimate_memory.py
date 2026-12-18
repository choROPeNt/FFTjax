"""
Device memory of every benchmark-3 solver at a target grid, from XLA's own
buffer assignment: no solve runs and nothing grid-sized is allocated at the
target size.

Each solver's jitted single-device body is compiled at two small grids with the
same materials as elastic_solve.py (random phase and orientation: memory does
not depend on the values). From ``compiled.memory_analysis()``:

    peak = arguments + outputs + temporaries - aliased

which is linear in the voxel count. The bytes per voxel are extrapolated to the
target grid and split over 1, 2, 4 ... devices. That is an ideal split: the
sharded solve also holds the all-to-all transpose buffers, so leave headroom.
The two small grids should give the same bytes per voxel. If they don't, the
fixed overhead (compiled code, per-phase tensors) still matters at that size.

    python benchmark/benchmark_3/estimate_memory.py                       # 700x700x99, H100
    python benchmark/benchmark_3/estimate_memory.py --target 600 600 85 --device-gb 40
    JAX_PLATFORMS=cpu python benchmark/benchmark_3/estimate_memory.py     # CPU buffer assignment

The numbers are for the backend that runs the script (GPU buffer assignment
differs a little from CPU's, e.g. cuFFT workspaces). Not included: the CUDA
runtime baseline (~130 MB per device), and the caller's copies of the phase
and orientation arrays (``inputs`` column: 32 B/voxel, resident during the solve).
"""

import os
import sys

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
from math import prod

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)
import jax
import jax.numpy as jnp
import numpy as np

from elastic_solve import EPS_BAR, MAXITER, SOLVER_CONFIGS, TOLER_LIN, build_materials
from fftjax.materialmodels.assembly import assemble_C_field
from fftjax.operators.galerkin import build_galerkin_projector
from fftjax.operators.green import build_freq_grid, build_reference_green_operator
from fftjax.solvers.elliptic.vector.displacement_based import _solve_displacement_based_local
from fftjax.solvers.elliptic.vector.lippmann_schwinger import _ls_local_jit
from fftjax.solvers.elliptic.vector.mixed_bc import _ZERO_CONTROL, _solve_mixed_bc_dc_identity_local

jax.config.update("jax_enable_x64", True)


def lowered(formulation: str, scheme: str, n: tuple[int, int, int], L: tuple[float, ...]):
    """The jitted single-device solve body that solve_elastic runs, lowered at grid n."""
    rng = np.random.default_rng(0)
    Nv = prod(n)
    phase = jnp.asarray(rng.integers(0, 2, Nv).astype(np.int32))
    d = rng.normal(size=(3, Nv))
    orientations = jnp.asarray(d / np.linalg.norm(d, axis=0))
    materials = build_materials(orientations)
    C = assemble_C_field(materials, phase)
    eps_bar = jnp.asarray(EPS_BAR)
    zero = jnp.zeros((3, 3))

    if formulation == "lippmann_schwinger":
        op = build_reference_green_operator(n, L, materials, scheme=scheme)
        return _ls_local_jit.lower(C, op, eps_bar, None, TOLER_LIN, n=n, maxiter_lin=MAXITER)
    if formulation == "fourier_galerkin":
        op = build_galerkin_projector(n, L, scheme=scheme)
        return _solve_mixed_bc_dc_identity_local.lower(
            C, op, eps_bar, zero, TOLER_LIN, n=n, control=_ZERO_CONTROL, maxiter_lin=MAXITER)
    if formulation == "displacement":
        xi = build_freq_grid(n, L)
        return _solve_displacement_based_local.lower(
            n, C, xi, eps_bar, _ZERO_CONTROL, zero, TOLER_LIN, MAXITER, None)
    raise ValueError(formulation)


def peak_bytes(lowered_fn) -> tuple[int, dict]:
    m = lowered_fn.compile().memory_analysis()
    parts = {"args": m.argument_size_in_bytes, "out": m.output_size_in_bytes,
             "temp": m.temp_size_in_bytes, "alias": m.alias_size_in_bytes}
    return parts["args"] + parts["out"] + parts["temp"] - parts["alias"], parts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target", type=int, nargs=3, default=(700, 700, 99), metavar=("NX", "NY", "NZ"))
    parser.add_argument("--probe", type=int, nargs=3, default=(100, 100, 14), metavar=("NX", "NY", "NZ"),
                         help="larger of the two small grids compiled (the other is half of it)")
    parser.add_argument("--device-gb", type=float, default=94.0, help="device memory (H100: 94)")
    parser.add_argument("--mem-fraction", type=float,
                         default=float(os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION", 0.75)),
                         help="allocator cap as a fraction of device memory (JAX default 0.75)")
    parser.add_argument("--devices", type=int, nargs="+", default=[1, 2, 4])
    args = parser.parse_args()

    target = tuple(args.target)
    probes = [tuple(max(2, v // 2) for v in args.probe), tuple(args.probe)]
    L = (1.0, 1.0, 1.0)                 # memory does not depend on the domain size
    Nv_t = prod(target)
    limit_gb = args.device_gb * args.mem_fraction
    inputs_bpv = 4 + 3 * 8              # caller's phase (int32) + orientations (3 x float64)

    print(f"backend {jax.default_backend()}, target {'x'.join(map(str, target))} = {Nv_t / 1e6:.2f} M voxels, "
          f"limit {args.device_gb:g} GB x {args.mem_fraction:g} = {limit_gb:.1f} GB per device")
    dev_cols = " ".join(f"{f'{d} dev [GB]':>11}" for d in args.devices)
    print(f"{'solver':<13} {'B/voxel':>16} {'inputs':>7} {'total [GB]':>11} {dev_cols}")
    for label, formulation, scheme in SOLVER_CONFIGS:
        bpv = []
        for n in probes:
            total, _ = peak_bytes(lowered(formulation, scheme, n, L))
            bpv.append(total / prod(n))
        per_voxel = bpv[-1] + inputs_bpv
        total_gb = per_voxel * Nv_t / 1e9
        cells = []
        for d in args.devices:
            gb = total_gb / d
            ok = "ok" if gb <= limit_gb else "NO"
            ndiv = target[0] % d == 0 and target[1] % d == 0
            cells.append(f"{gb:8.1f} {ok}" + ("" if ndiv else "*"))
        print(f"{label:<13} {bpv[0]:7.0f} / {bpv[-1]:6.0f} {inputs_bpv:>7} {total_gb:>11.1f} "
              + " ".join(f"{c:>11}" for c in cells))
    print("B/voxel: at the two probe grids (should agree). total = (B/voxel + inputs) x voxels; "
          "per device = total / devices, ideal split. * = Nx, Ny not divisible by that device count.")


if __name__ == "__main__":
    main()
