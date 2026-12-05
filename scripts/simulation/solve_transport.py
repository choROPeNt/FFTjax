"""
Solve scalar transport -- heat conduction or Fickian diffusion -- on a loaded
microstructure: steady homogenization (optionally the effective
conductivity/diffusivity tensor) or the transient PDE
``c du/dt = div(K grad u) + s``.

The config has exactly one of a ``thermal:`` or a ``diffusion:`` section,
read the same way; ``analysis`` picks steady or transient.

Config (``thermal:`` shown; ``diffusion:`` takes diffusion_* materials)
------
    thermal:
      input: output/generation/rve_random_small_phi-0.35_seed-67.xdmf
      materials:                    # indexed by 0-based phase id
        - {model: thermal_isotropic, k: 2.0e-4, rho_cp: 1.32e-3, name: epoxy}
        - {model: thermal_transverse_isotropic, k_L: 1.05e-2, k_T: 8.4e-4,
           rho_cp: 1.32e-3, fiber_dir: [0, 0, 1], name: carbon fiber}
      analysis: transient           # or steady
      grad_bar: [0.0, 0.0, 0.0]     # macroscopic gradient (3,)
      # steady only:
      control: [0, 0, 0]            # 1 = flux-controlled entry
      flux_goal: [0, 0, 0]
      effective: true               # also the (3, 3) effective tensor
      # transient only:
      t_end: 0.1                    # with n_steps equal steps, or `times: [...]`
      n_steps: 20
      initial: 0.0                  # scalar or per-phase list (u' at t = 0)
      source: [0.0, 1.0e-2]         # scalar or per-phase list, volumetric
      toler_lin: 1.0e-8
      maxiter: 1000
      write_fields: true            # true / false
    output:   output/simulation
    jobname:  rve_heat
    log_level: increment            # see utils.monitor

Domain decomposition: top-level ``devices: {decompose: auto | off | N}``
(default auto: all GPUs, else the virtual CPU devices; see utils.devices).

Usage
-----
    python scripts/simulation/solve_transport.py configs/simulation/thermal_example.yaml
    python scripts/simulation/solve_transport.py configs/simulation/diffusion_example.yaml --log-level solve

Output
------
    <output>/<jobname>.h5 / .xdmf   -- per increment: gradient, flux,
        temperature/concentration (absolute) and its periodic part, plus
        phase (and orientation); time = load fraction (steady) or time (transient)
    <output>/<stats>                -- utils.io.stats.StatsTable rows; optional
        top-level ``stats`` key, default "<jobname>_stats.npy" (.npy or .csv)
    <output>/<jobname>_effective.txt -- the (3, 3) effective tensor, if requested
"""

import argparse
import sys
from contextlib import nullcontext
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, "src")

import utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)
import jax.numpy as jnp

from materialmodels.base import ConductivityModel, DiffusivityModel
from materialmodels.factory import build_material
from problems import diffusion, thermal
from utils.devices import configure_devices
from utils.config import field_write_mode, load_config
from utils.io.reader import SimulationReader
from utils.io.stats import StatsTable
from utils.io.xdmf_writer import IncrementalWriter
from utils.monitor import add_log_level_argument, monitor_from

# physics -> (material base, steady, transient, effective, field name, tensor name)
_PHYSICS = {
    "thermal":   (ConductivityModel, thermal.solve_thermal, thermal.solve_thermal_transient,
                  thermal.effective_conductivity, "temperature", "K_eff"),
    "diffusion": (DiffusivityModel, diffusion.solve_diffusion, diffusion.solve_diffusion_transient,
                  diffusion.effective_diffusivity, "concentration", "D_eff"),
}


def per_phase(value, phase_np: np.ndarray, n_materials: int, key: str) -> jnp.ndarray | float:
    """A scalar as is; a per-phase list mapped onto the voxels."""
    if np.ndim(value) == 0:
        return float(value)
    values = np.asarray(value, dtype=float)
    if values.shape != (n_materials,):
        raise ValueError(f"{key}: expected a scalar or one value per phase ({n_materials}), got {value!r}")
    return jnp.asarray(values[phase_np])


def output_times(tcfg: dict) -> np.ndarray:
    """``times`` as given, else ``n_steps`` equal steps to ``t_end``."""
    if tcfg.get("times") is not None:
        return np.asarray(tcfg["times"], dtype=float)
    t_end, n_steps = float(tcfg["t_end"]), int(tcfg["n_steps"])
    return np.linspace(t_end / n_steps, t_end, n_steps)


def main() -> int:
    parser = argparse.ArgumentParser(description="Solve heat conduction or diffusion on a microstructure")
    parser.add_argument("config", type=Path, help="YAML configuration file")
    add_log_level_argument(parser)
    args = parser.parse_args()

    cfg = load_config(args.config)
    sections = [k for k in _PHYSICS if k in cfg]
    if len(sections) != 1:
        print(f"error: the config needs exactly one of {list(_PHYSICS)} sections, got {sections}",
              file=sys.stderr)
        return 2
    physics = sections[0]
    pcfg = cfg[physics]
    base, solve_steady, solve_transient, effective, field_name, tensor_name = _PHYSICS[physics]
    analysis = pcfg.get("analysis", "steady")
    if analysis not in ("steady", "transient"):
        print(f"error: {physics}.analysis must be 'steady' or 'transient', got {analysis!r}", file=sys.stderr)
        return 2
    print(f"Config : {args.config}   ({physics}, {analysis})")

    # ── microstructure and materials ────────────────────────────────────────
    src = pcfg["input"]
    input_L  = tuple(pcfg["input_L"])  if pcfg.get("input_L")  else None
    input_dx = tuple(pcfg["input_dx"]) if pcfg.get("input_dx") else None
    print(f"Input  : {src}")
    n, L, phase_np, orientations_np, *_ = SimulationReader(
        src, L=input_L, dx=input_dx,
        phase_key=pcfg.get("phase_key", "phase"),
        orientation_key=pcfg.get("orientation_key", "orientation"),
    ).read()
    phase = jnp.array(phase_np)
    print(f"Grid   : {n}   L = {tuple(f'{v:.4g}' for v in L)}   phi = {float(np.mean(phase_np > 0)):.3f}")
    print(f"Devices: {configure_devices(cfg, n)}")

    materials = [build_material(m, orientations=jnp.array(orientations_np)) for m in pcfg["materials"]]
    for i, m in enumerate(materials):
        print(f"  phase {i}: {m}")
        if not isinstance(m, base):
            print(f"error: phase {i} is not a {base.__name__}, as {physics} needs", file=sys.stderr)
            return 2

    grad_bar = jnp.asarray(pcfg.get("grad_bar", [0.0, 0.0, 0.0]), dtype=jnp.float64)
    toler_lin = float(pcfg.get("toler_lin", 1e-8))
    maxiter = int(pcfg.get("maxiter", 1000))

    # ── output ──────────────────────────────────────────────────────────────
    output, jobname = cfg["output"], cfg["jobname"]
    stem = f"{output}/{jobname}"
    Path(output).mkdir(parents=True, exist_ok=True)
    write_fields = field_write_mode(pcfg.get("write_fields", True)) != "none"
    static = {"phase": phase_np.reshape(n).astype(np.float32)}
    if orientations_np is not None:
        static["orientation"] = orientations_np.T.reshape(*n, 3).astype(np.float64)

    stats = StatsTable()
    writer_cm = (IncrementalWriter(stem, grid_shape=n, grid_length=L, static_fields=static)
                 if write_fields else nullcontext(None))
    with monitor_from(cfg, args.log_level), writer_cm as w:
        observers = [o for o in (w, stats) if o is not None]
        if analysis == "steady":
            control = pcfg.get("control")
            flux_goal = pcfg.get("flux_goal")
            results = solve_steady(
                n, L, phase, materials, grad_bar,
                control=tuple(int(c) for c in control) if control else None,
                flux_goal=jnp.asarray(flux_goal, dtype=jnp.float64) if flux_goal else None,
                toler_lin=toler_lin, maxiter=maxiter, observers=observers,
            )
        else:
            times = output_times(pcfg)
            initial = per_phase(pcfg.get("initial", 0.0), phase_np, len(materials), "initial")
            source = per_phase(pcfg.get("source", 0.0), phase_np, len(materials), "source")
            results = solve_transient(
                n, L, phase, materials, times, grad_bar, initial, source,
                toler_lin=toler_lin, maxiter=maxiter, observers=observers,
            )

    K_eff = None
    if analysis == "steady" and pcfg.get("effective", False):
        K_eff = effective(n, L, phase, materials, toler_lin=toler_lin, maxiter=maxiter)
        print(f"\n{tensor_name} =")
        for row in K_eff:
            print("  [" + "  ".join(f"{v: .6e}" for v in row) + "]")
        np.savetxt(f"{stem}_effective.txt", K_eff, header=f"{tensor_name} (3, 3), {physics}")

    final = results[-1]
    if write_fields:
        with h5py.File(stem + ".h5", "a") as f:
            f.attrs["n"] = np.array(n, dtype=int)
            f.attrs["L"] = np.array(L, dtype=float)
            f.attrs["input"] = str(src)
            f.attrs["physics"] = physics
            f.attrs["analysis"] = analysis
            f.attrs["grad_bar"] = np.asarray(grad_bar, dtype=float)
            f.attrs["material_repr"] = np.array([repr(m) for m in materials], dtype=object)
            f.attrs["converged"] = bool(final.solution.converged)
            f.attrs["t_final"] = float(final.t)
            if K_eff is not None:
                f.attrs[tensor_name] = K_eff
        print(f"Written → {stem}.h5 / .xdmf   ({field_name}, gradient, flux)")
    stats_path = stats.write(Path(output) / cfg.get("stats", f"{jobname}_stats.npy"))
    print(f"Written → {stats_path}")
    if K_eff is not None:
        print(f"Written → {stem}_effective.txt")

    ok = bool(final.solution.converged)
    if not ok:
        print(f"!! not converged at step {final.step} (t={final.t:.4g})", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
