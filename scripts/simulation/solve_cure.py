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
      n_devices: auto               # domain decomposition cap (auto = all; on CPU set
                                    # FFTJAX_CPU_DEVICES, e.g. in .env)
      heat: true                    # RVE temperature field with cure heat (mean = cycle);
                                    # false: uniform temperature
      toler_lin: 1.0e-8
      maxiter_lin: 2000
      write_fields: true
      part:                         # optional: through-thickness heat + cure of the laminate
        thickness: 10.0             # mm, closed mould, both faces at the cycle temperature
        n_z: 41                     # nodes through the thickness
        dt: 2.0                     # s
        depths: [0.5, 0.0]          # RVE positions, fraction of thickness (0.5 = mid-plane)
        final_hold: 60.0            # min at the end temperature, so the inside cools down too
        write_every: 60.0           # s between written part increments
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
    with ``part``: <jobname>_part.h5 / .xdmf (through-thickness temperature,
        degree_of_cure, Tg, temperature_excess over the mould) and
        _part_history.npz, then the RVE outputs per depth as
        <jobname>_depth-<d>.h5 / .xdmf / _stats.npy
"""

import argparse
import sys
from contextlib import nullcontext
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, "src")

import utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)
import jax
import jax.numpy as jnp

from materialmodels.cure.card import build_cure_materials, build_cure_thermal, load_card
from problems.cure import TRACTION_FREE, RVEHeat, cure_cycle, solve_cure
from problems.cure_part import resample_history, solve_through_thickness, transverse_conductivity_table
from operators.fft_distributed import choose_device_count
from utils.config import field_write_mode, load_config
from utils.io.reader import SimulationReader
from utils.io.stats import StatsTable
from utils.io.xdmf_writer import IncrementalWriter
from utils.monitor import add_log_level_argument, monitor_from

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

    n_devices = ccfg.get("n_devices")
    n_devices = None if n_devices in (None, "auto") else int(n_devices)
    used = choose_device_count(n, n_devices)
    print(f"Devices: {used} of {jax.local_device_count()} {jax.default_backend()} device(s)"
          + ("" if used == jax.local_device_count() or n_devices is not None else
             f"  (grid {n[0]}x{n[1]} not divisible by more; set geometry.grid_multiple)"))

    heat = None
    if ccfg.get("heat", True):
        resin_th, fiber_th = build_cure_thermal(values, matrix.tg)
        heat = RVEHeat(n, tuple(v * 1e-3 for v in L), phase, resin_th, fiber_th,
                       fiber.elastic.fiber_dir, n_devices=n_devices)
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
                maxiter_lin=int(ccfg.get("maxiter_lin", 2000)), n_devices=n_devices,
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

    pcfg = ccfg.get("part")
    if pcfg is None:
        return 0 if run_rve(jobname, times, temps) else 1

    # ── part scale: through-thickness heat + cure, then the RVE at each depth ─
    resin, fiber_th = build_cure_thermal(values, matrix.tg)
    Vf = float(phase_np.mean())
    k_lo, k_hi = (float(resin.conductivity(a, T)) for a, T in ((0.0, resin.K_T_range[1]),
                                                                (1.0, resin.K_T_range[0])))
    k_table = transverse_conductivity_table(
        n, L, phase, fiber_th["k_L"], fiber_th["k_T"], np.linspace(k_lo, k_hi, 5), fiber_dir=fiber_dir)
    print(f"\nPart   : {resin}")
    print("  k_eff across fibers (RVE): "
          + ", ".join(f"{km:.3f} -> {ke:.3f}" for km, ke in zip(*k_table)) + " W/(m K)")
    thickness = float(pcfg["thickness"]) * 1e-3
    n_z = int(pcfg.get("n_z", 41))
    # The cycle ends when the MOULD reaches its end temperature; hold there so
    # the inside of a thick part cools down too.
    final_hold = float(pcfg.get("final_hold", 60.0))
    t_mould, T_mould = cure_cycle(T_start, list(cycle["segments"]) + [{"hold": final_hold}],
                                  dt=dt_rve, max_dT=max_dT)
    hist = solve_through_thickness(
        matrix.kinetics, resin, fiber_th, Vf, k_table, thickness, t_mould, T_mould, T_start,
        alpha_start=alpha_start, n_z=n_z, dt=float(pcfg.get("dt", 2.0)))
    over = hist.T - hist.T_mould[:, None]
    cooling = np.cumsum(np.gradient(hist.T_mould) < 0.0) > 0     # from the first cool-down on
    print(f"  {thickness * 1e3:g} mm, {n_z} nodes, {len(hist.t)} steps")
    for label, mask in (("exotherm (before cool-down)", ~cooling), ("cool-down lag", cooling)):
        o = np.where(mask[:, None], over, -np.inf)
        i_max = np.unravel_index(np.argmax(o), o.shape)
        print(f"  {label}: max T - T_mould = {over[i_max]:.1f} K at t = {hist.t[i_max[0]] / 3600:.2f} h, "
              f"z = {hist.z[i_max[1]] * 1e3:.2f} mm")

    residual_excess = np.abs(over[-1]).max()
    if residual_excess > 1.0:
        print(f"!! part still {residual_excess:.1f} K off the mould temperature at the end; "
              "raise part.final_hold", file=sys.stderr)

    every = max(1, int(round(float(pcfg.get("write_every", 60.0)) / (hist.t[1] - hist.t[0]))))
    keep = np.unique(np.r_[np.arange(0, len(hist.t), every), len(hist.t) - 1])
    dz_mm = hist.z[1] * 1e3
    part_stem = f"{output}/{jobname}_part"
    with IncrementalWriter(part_stem, grid_shape=(1, 1, n_z), grid_length=(dz_mm, dz_mm, n_z * dz_mm)) as w:
        for k, i in enumerate(keep):
            T_i, a_i = hist.T[i].reshape(1, 1, n_z), hist.alpha[i].reshape(1, 1, n_z)
            w.write_increment(k, {"temperature": T_i, "degree_of_cure": a_i,
                                  "glass_transition_temperature": np.asarray(matrix.tg(a_i)),
                                  "temperature_excess": T_i - hist.T_mould[i]}, time=float(hist.t[i]))
    np.savez(f"{part_stem}_history.npz", t=hist.t, z=hist.z, T=hist.T, alpha=hist.alpha, T_mould=hist.T_mould)
    print(f"Written → {part_stem}.h5 / .xdmf, {part_stem}_history.npz")

    ok = True
    for depth in pcfg.get("depths", [0.5]):
        T_d, a_d = hist.at(float(depth))
        idx = resample_history(hist.t, T_d, a_d, dt_max=dt_rve * 60.0,
                               max_dT=float(max_dT) if max_dT else 2.0)
        ok &= run_rve(f"{jobname}_depth-{float(depth):.2f}", hist.t[idx], T_d[idx])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
