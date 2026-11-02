"""
Phase-field fracture (mechanics + AT2 damage) on a loaded microstructure — YAML-driven.

Loads an existing microstructure (XDMF/HDF5, e.g. from
scripts/generation/generate_weave.py or generate_rve.py) via
utils.io.reader.SimulationReader, then solves the staggered mechanics<->
phase-field problem under a prescribed macroscopic strain via
problems.fracture.solve_fracture_incremental, which also owns writing each
accepted increment to the XDMF/HDF5 output. Geometry/damage-model logic and
solver wiring both live outside this script -- see src/generation/,
src/materialmodels/, src/problems/fracture.py, src/problems/incremental.py.

Anisotropic materials (e.g. transverse_isotropic, like
scripts/simulation/solve_mechanics.py's example) are usable here too -- the
Amor-split driving force uses an isotropized (lambda, mu) proxy of each
material's elastic_stiffness_tensor() (materialmodels.phasefield.
driving_force.lame_field), exact for an isotropic material, an
approximation for an anisotropic one.

``stepping.mode`` selects how the target strain is reached -- see
solve_mechanics.py's docstring, same three modes. ``stepping.dt_step`` is
the load-fraction increment *size* for "fixed"; the damage equation's own
viscous-regularisation timestep (``fracture.eta``'s partner) isn't a config
value at all -- problems.fracture.solve_fracture_incremental derives it
itself as the real per-increment gap in load fraction, so it's always
correct even under "automatic" stepping's varying step size.

Damage/history are carried in from the input file if present (an npz
preprocessor archive with d_init/H_init, see utils.io.reader.SimulationReader)
and threaded across increments internally; both start at zero for a fresh
XDMF/VTU geometry file with no prior damage state.

String values in the YAML support {variable} interpolation:
  output:  "output/simulation"
  jobname: "{fracture.input.stem}"
  stats:   "{jobname}_stats.csv"   # optional, see Output below

Usage
-----
    python scripts/simulation/solve_fracture.py configs/simulation/fracture_example.yaml
    # progress detail (default: the config's top-level log_level, else
    # "increment" -- one line per step); see utils.monitor:
    python scripts/simulation/solve_fracture.py <config> --log-level sweep

Output
------
    <output>/<jobname>.h5
    <output>/<jobname>.xdmf
    <output>/<stats>   -- one row per accepted increment (utils.io.stats.
        StatsTable of the FractureIncrement): step, t, dt, converged,
        wall_time, then {staggered,mech,damage}_{converged,iterations,residual}
        (mech/damage CG iterations summed over the sweeps, staggered residual
        = err_abs), eps_bar (6,), sigma_bar (6,), mises_stress, pressure,
        damage_mean, damage_max, err_rel. ``stats`` is an optional config key,
        default "<jobname>_stats.npy" -- its extension (.npy or .csv) picks
        the format.
"""

import argparse
import sys
from pathlib import Path
from typing import cast

import h5py
import numpy as np

sys.path.insert(0, "src")

import utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)
import jax.numpy as jnp

from materialmodels.base import PhaseFieldMaterial
from materialmodels.factory import build_material
from problems.fracture import solve_fracture_incremental
from utils.config import load_config
from utils.io.reader import SimulationReader
from utils.io.stats import StatsTable
from utils.io.xdmf_writer import IncrementalWriter
from utils.monitor import add_log_level_argument, monitor_from


def main():
    parser = argparse.ArgumentParser(
        description="Solve mechanics + AT2 phase-field damage on a loaded microstructure (XDMF/HDF5)"
    )
    parser.add_argument("config", type=Path, help="YAML configuration file")
    add_log_level_argument(parser)
    args = parser.parse_args()

    cfg  = load_config(args.config)
    fcfg = cfg["fracture"]
    scfg = fcfg.get("stepping", {})
    print(f"Config : {args.config}")

    # ── load microstructure (+ any prior damage state) ───────────────────────
    # input_L/input_dx are only needed for a metadata-less input (.npy, or a
    # bare .h5 with no n/L attrs) -- every other format (.xdmf/.vtu/.vti/.npz)
    # carries its own grid length and ignores these (with a warning if given
    # anyway). See utils.io.reader.SimulationReader.
    src = fcfg["input"]
    input_L  = tuple(fcfg["input_L"])  if fcfg.get("input_L")  else None
    input_dx = tuple(fcfg["input_dx"]) if fcfg.get("input_dx") else None
    phase_key = fcfg.get("phase_key", "phase")
    orientation_key = fcfg.get("orientation_key", "orientation")
    print(f"Input  : {src}")
    n, L, phase_np, orientations_np, _, vf_np, d_init_np, H_init_np = SimulationReader(
        src, L=input_L, dx=input_dx, phase_key=phase_key, orientation_key=orientation_key,
    ).read()
    phase = jnp.array(phase_np)
    d_init = jnp.array(d_init_np)
    H_init = jnp.array(H_init_np)
    print(f"Grid   : {n}   phi = {float(np.mean(phase_np > 0)):.3f}   "
          f"d_init max = {float(d_init_np.max()):.4f}")

    # ── materials (list, indexed by 0-based phase id; see module docstring) ──
    # cast: build_material() returns the thin ConstitutiveModel ABC (no
    # .k_res/.Gc); every concrete model this factory builds satisfies the
    # richer PhaseFieldMaterial protocol needed for the AT2 damage solve.
    # orientations: passed through so a phase config'd with `fiber_dir:
    # from_input` (transverse_isotropic only) picks up this geometry's own
    # per-voxel orientation field -- ignored by every other config.
    orientations = jnp.array(orientations_np)
    materials = [cast(PhaseFieldMaterial, build_material(m, orientations=orientations))
                 for m in fcfg["materials"]]
    for i, m in enumerate(materials):
        print(f"  phase {i}: {m}  k_res={m.k_res}  Gc={m.Gc}")

    eps_bar_target = jnp.array(fcfg["eps_bar"], dtype=jnp.float64)

    # mixed strain/stress BC -- formulation="displacement" only (see
    # problems.fracture.solve_fracture docstring).
    control_cfg = fcfg.get("control")
    control = tuple(tuple(int(c) for c in row) for row in control_cfg) if control_cfg else None
    stress_bar_cfg = fcfg.get("stress_bar")
    stress_goal = jnp.array(stress_bar_cfg, dtype=jnp.float64) if stress_bar_cfg else None

    # ── output ────────────────────────────────────────────────────────────────
    output  = cfg["output"]
    jobname = cfg["jobname"]
    stem    = f"{output}/{jobname}"
    Path(output).mkdir(parents=True, exist_ok=True)
    # stats format is whatever this path's extension says (.npy or .csv) --
    # see utils.io.stats.write_stats. Default unchanged if `stats` is omitted.
    stats_path = Path(output) / cfg.get("stats", f"{jobname}_stats.npy")

    # ── solve: writer and stats table observe each accepted increment ─────────
    stats = StatsTable(extra=lambda r: {"err_rel": float(r.solution.err_rel)})
    mode = scfg.get("mode", "single")
    static = {
        "phase":       phase_np.reshape(n).astype(np.float32),
        "orientation": orientations_np.T.reshape(*n, 3).astype(np.float64),
    }
    with monitor_from(cfg, args.log_level), IncrementalWriter(stem, grid_shape=n, grid_length=L, static_fields=static) as w:
        # step 0 -- initial condition (t=0): whatever damage state was loaded
        # in (zero for a fresh geometry file), zero strain/stress/displacement.
        w.write_increment(0, {
            **static,
            "strain":       np.zeros((*n, 6)),
            "stress":       np.zeros((*n, 6)),
            "von_mises":    np.zeros(n),
            "displacement": np.zeros((*n, 3)),
            "damage":       d_init_np.reshape(n).astype(np.float64),
            "strain_energy_pos": np.zeros(n),
        }, time=0.0)

        results = solve_fracture_incremental(
            n, L, phase, materials, eps_bar_target,
            l0           = float(fcfg["l0"]),
            Gc           = float(fcfg["Gc"]) if fcfg.get("Gc") is not None else None,
            d_init       = d_init,
            H_init       = H_init,
            stepping     = mode,
            formulation  = fcfg.get("formulation", "lippmann_schwinger"),
            scheme       = fcfg.get("scheme", "rotated"),
            control      = control,
            stress_goal  = stress_goal,
            toler_lin    = float(fcfg.get("toler_lin", 1e-6)),
            maxiter_cg   = int(fcfg.get("maxiter_cg", 1000)),
            toler_helm   = float(fcfg.get("toler_helm", 1e-4)),
            maxiter_helm = int(fcfg.get("maxiter_helm", 300)),
            eta          = float(fcfg.get("eta", 0.0)),
            d_thres      = float(fcfg.get("d_thres", 0.95)),
            toler_st_abs = float(fcfg.get("toler_st_abs", 1e-2)),
            toler_st_rel = float(fcfg.get("toler_st_rel", 1e-3)),
            maxiter_st   = int(fcfg.get("maxiter_st", 200)),
            dt_step      = scfg.get("dt_step"),
            dt_init      = float(scfg.get("dt_init", 0.1)),
            dt_min       = float(scfg.get("dt_min", 1e-4)),
            dt_max       = float(scfg.get("dt_max", 0.5)),
            factor_inc   = float(scfg.get("factor_inc", 1.5)),
            factor_dec   = float(scfg.get("factor_dec", 0.5)),
            max_cutbacks = int(scfg.get("max_cutbacks", 5)),
            max_steps    = int(scfg.get("max_steps", 1000)),
            observers    = [w, stats],
        )

    final = results[-1]
    final_sol = final.solution
    with h5py.File(stem + ".h5", "a") as f:
        f.attrs["n"] = np.array(n, dtype=int)
        f.attrs["L"] = np.array(L, dtype=float)
        # initial conditions -- the prescribed loading and material setup that
        # produced this solve, so the output file is self-documenting even
        # without the original config.
        f.attrs["input"]       = str(src)
        f.attrs["eps_bar"]     = np.array(eps_bar_target, dtype=float)
        if control is not None:
            f.attrs["control"]    = np.array(control, dtype=int)
            f.attrs["stress_bar"] = np.array(stress_goal, dtype=float)
        f.attrs["material_name"] = np.array([getattr(m, "name", "") for m in materials], dtype=object)
        f.attrs["material_repr"] = np.array([repr(m) for m in materials], dtype=object)
        f.attrs["formulation"] = fcfg.get("formulation", "lippmann_schwinger")
        f.attrs["scheme"]      = fcfg.get("scheme", "rotated")
        f.attrs["l0"]          = float(fcfg["l0"])
        f.attrs["material_Gc"] = np.array([m.Gc for m in materials], dtype=float)
        f.attrs["toler_lin"]   = float(fcfg.get("toler_lin", 1e-6))
        f.attrs["maxiter_cg"]  = int(fcfg.get("maxiter_cg", 1000))
        f.attrs["stepping_mode"] = mode
        f.attrs["converged"]   = bool(final_sol.converged)
        f.attrs["t_final"]     = float(final.t)
        f.attrs["d_max_final"] = float(jnp.max(final_sol.d))

    stats.write(stats_path)

    print(f"Written → {stem}.h5 / .xdmf")
    print(f"Written → {stats_path}  ({stats_path.suffix[1:]}: {stats.dtype.names})")
    print("Open the .xdmf in ParaView with the 'Xdmf3ReaderT' reader.")


if __name__ == "__main__":
    main()
