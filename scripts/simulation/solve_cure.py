"""
Process-induced residual stresses of a curing fiber composite RVE: cure
kinetics + CHILE matrix + thermochemical eigenstrain along a prescribed cure
cycle and cool-down (problems.cure), with all material data from a literature
material card (configs/materials/*.yaml, every value with its source).

Config
------
    cure:
      input: output/generation/rve_rtm6_phi-0.4_seed-67.xdmf
      card:  configs/materials/rtm6_carbon.yaml
      fiber_dir: [0, 0, 1]          # or from_input (per-voxel orientation)
      cycle: card                   # the card's cure_cycle, or {T_start, segments}
      dt: 5.0                       # default step [min]; segments may set their own dt
      max_dT: 2.0                   # cap on the temperature change per step [K]
      alpha_start: 0.0
      boundary: traction_free       # or constrained (macroscopic strain held at 0)
      heat: true                    # RVE temperature field with cure heat (mean = cycle);
                                    # false: uniform temperature
      toler_lin: 1.0e-8
      maxiter_lin: 2000
      write_fields: true
    devices:
        decompose: auto             # domain decomposition: auto | off | N (utils.devices)
    output:   output/simulation
    jobname:  cure_rtm6
    log_level: increment

Usage
-----
    python scripts/simulation/solve_cure.py configs/simulation/cure_rtm6_example.yaml

Output
------
    <output>/<jobname>.h5 / .xdmf  -- per step: strain, stress, von_mises,
        displacement, eigenstrain, hydrostatic_stress, degree_of_cure,
        glass_transition_temperature, temperature (+ phase); time = t [s]
    <output>/<jobname>_stats.npy   -- per step: T, alpha, Tg, E_matrix,
        eps_bar (free thermochemical strain), matrix stress measures
"""

import argparse
import sys
from contextlib import nullcontext
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, "src")

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)
import jax.numpy as jnp

from fftjax.materialmodels.cure.card import build_cure_materials, build_cure_thermal, load_card
from fftjax.problems.cure import TRACTION_FREE, RVEHeat, cure_cycle, solve_cure
from fftjax.utils.config import config_maxiter_lin, field_write_mode, load_config
from fftjax.utils.devices import configure_devices
from fftjax.utils.io.reader import SimulationReader
from fftjax.utils.io.stats import StatsTable
from fftjax.utils.io.xdmf_writer import IncrementalWriter
from fftjax.utils.monitor import add_log_level_argument, monitor_from

_BOUNDARY = {"traction_free": TRACTION_FREE, "constrained": ((0, 0, 0), (0, 0, 0), (0, 0, 0))}


def main() -> int:
    parser = argparse.ArgumentParser(description="Cure residual stresses of a fiber composite RVE")
    parser.add_argument("config", type=Path, help="YAML configuration file")
    add_log_level_argument(parser)
    args = parser.parse_args()

    cfg = load_config(args.config)
    ccfg = cfg["cure"]
    print(f"Config : {args.config}")

    # ── microstructure ──────────────────────────────────────────────────────
    src = ccfg["input"]
    n, L, phase_np, orientations_np, *_ = SimulationReader(src).read()
    phase_np = (np.asarray(phase_np) > 0).astype(np.int32)      # 0 matrix, 1 fiber
    phase = jnp.array(phase_np)
    print(f"Input  : {src}")
    print(f"Grid   : {n}   L = {tuple(f'{v:.4g}' for v in L)}   Vf = {phase_np.mean():.3f}")

    # ── literature card ─────────────────────────────────────────────────────
    values, sources, unverified = load_card(ccfg["card"])
    fiber_dir = ccfg.get("fiber_dir", [0.0, 0.0, 1.0])
    if fiber_dir == "from_input":
        fiber_dir = jnp.asarray(orientations_np)
    matrix, fiber = build_cure_materials(values, fiber_dir=fiber_dir)
    print(f"Card   : {ccfg['card']}  ({len(sources)} sources)")
    print(f"  {matrix}\n  {matrix.kinetics}\n  {fiber}")
    if unverified:
        print(f"  {len(unverified)} unverified values:")
        for path, value, source, note in unverified:
            print(f"    {path} = {value}  [{source}]" + (f"  -- {note}" if note else ""))

    cycle = values["cure_cycle"] if ccfg.get("cycle", "card") == "card" else ccfg["cycle"]
    T_start = float(cycle["T_start"])
    dt_rve = float(ccfg.get("dt", 5.0))
    max_dT = ccfg.get("max_dT")
    times, temps = cure_cycle(T_start, cycle["segments"], dt=dt_rve, max_dT=max_dT)
    control = _BOUNDARY[ccfg.get("boundary", "traction_free")]
    print(f"Cycle  : {T_start:g} degC, {times[-1] / 3600:.2f} h, end {temps[-1]:g} degC, "
          f"boundary {ccfg.get('boundary', 'traction_free')}")

    output, jobname = cfg["output"], cfg["jobname"]
    Path(output).mkdir(parents=True, exist_ok=True)
    write_fields = field_write_mode(ccfg.get("write_fields", True)) != "none"
    alpha_start = float(ccfg.get("alpha_start", 0.0))

    print(f"Devices: {configure_devices(cfg, n)}")

    heat = None
    if ccfg.get("heat", True):
        resin_th, fiber_th = build_cure_thermal(values, matrix.tg)
        heat = RVEHeat(n, tuple(v * 1e-3 for v in L), phase, resin_th, fiber_th,
                       fiber.elastic.fiber_dir)
        print("Heat   : RVE temperature field with cure heat; the cycle prescribes its mean")

    def run_rve(job, times, temps) -> bool:
        stem = f"{output}/{job}"
        print(f"\nRVE    : {job}, {len(times)} steps")
        stats = StatsTable()
        static = {"phase": phase_np.reshape(n).astype(np.float32)}
        writer_cm = (IncrementalWriter(stem, grid_shape=n, grid_length=L, static_fields=static)
                     if write_fields else nullcontext(None))
        with monitor_from(cfg, args.log_level), writer_cm as w:
            observers = [o for o in (w, stats) if o is not None]
            results = solve_cure(
                n, L, phase, matrix, fiber, times, temps, T_start=T_start,
                alpha_start=alpha_start, heat=heat, control=control,
                toler_lin=float(ccfg.get("toler_lin", 1e-8)),
                maxiter_lin=config_maxiter_lin(ccfg, 2000),
                observers=observers,
            )
        final = results[-1]
        macro = final.solution.macroscopic()
        print(f"Final  : t = {final.t / 3600:.2f} h   T = {macro['T']:.1f} degC   "
              f"alpha = {macro['alpha']:.3f}   Tg = {macro['Tg']:.1f} degC")
        if heat is not None:
            spread = max(r.solution.macroscopic()["T_spread"] for r in results)
            print(f"  max temperature spread in the RVE over the history = {spread:.3e} K")
        print(f"  free strain eps_bar (Voigt) = {np.array2string(macro['eps_bar'], precision=5)}")
        print(f"  matrix von Mises mean / max = {macro['matrix_mises_mean']:.1f} / "
              f"{macro['matrix_mises_max']:.1f} MPa")
        print(f"  matrix hydrostatic min / max = {macro['matrix_hydro_min']:.1f} / "
              f"{macro['matrix_hydro_max']:.1f} MPa")
        if write_fields:
            with h5py.File(stem + ".h5", "a") as f:
                f.attrs["n"] = np.array(n, dtype=int)
                f.attrs["L"] = np.array(L, dtype=float)
                f.attrs["input"] = str(src)
                f.attrs["card"] = str(ccfg["card"])
                f.attrs["material_repr"] = np.array([repr(matrix), repr(fiber)], dtype=object)
                f.attrs["converged"] = bool(final.solution.converged)
            print(f"Written → {stem}.h5 / .xdmf")
        print(f"Written → {stats.write(Path(output) / f'{job}_stats.npy')}")
        ok = bool(final.solution.converged)
        if not ok:
            print(f"!! not converged at step {final.step} (t={final.t:.4g} s)", file=sys.stderr)
        return ok

    return 0 if run_rve(jobname, times, temps) else 1


if __name__ == "__main__":
    sys.exit(main())
