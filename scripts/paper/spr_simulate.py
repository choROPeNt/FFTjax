"""
Simulation chain of the paper's application study, per micrograph SVE:
optional cure -> transverse tension with phase-field fracture -> damage-dependent
permeation.

1. Geometry: SVE windows of ``spr_active_learning.py`` (ensemble.npz, fiber
   instance labels), block-coarsened by ``coarsen``, fibers pulled apart to at
   least ``fiber_gap_um`` of matrix between different instances (rounded up to
   voxels; contacts left by segmentation and coarsening), optionally mirrored to a periodic cell, and an
   interphase shell of ``interphase_um`` around each fiber (phase 2). One voxel
   layer along the fibers (z).
2. Cure (``cure.enabled``, or --cure / --no-cure): problems.cure along the card's
   cycle, traction-free. Its residual state (eps_res, sigma_res) becomes the
   eigenstrain eps* = (eps_res - <eps_res>) - C^-1 : sigma_res of the fracture
   materials, so the unloaded fracture cell is exactly in that state whatever
   the cure card's stiffness; the applied strain counts from the cured state.
3. Fracture: AT2 + Amor, rotated Lippmann-Schwinger, eps_xx driven, all other
   macroscopic stresses zero, until <sigma_xx> falls below ``stop_ratio`` times
   its peak (or eps_xx is reached). Step 0 solves the unloaded cell (cure-induced
   damage, if any). A material with ``strength`` instead of ``Gc`` gets the
   effective toughness Gc = 3 l0 (16 strength / 9)^2 / E of the AT2 strength.
4. Permeation (``permeation.enabled``): per accepted increment and contrast,
   P(x) = (1 - h) P_phase + h P_cr with h = [d >= d_cr], P_matrix = 1; the
   effective in-plane P_xx, P_yy (= P_eff / P_m) from unit pressure gradients.

    python scripts/paper/spr_simulate.py configs/simulation/spr_simulate.yaml
    python scripts/paper/spr_simulate.py <config> --no-cure --no-permeation --indices 0 17 401
    python scripts/paper/spr_simulate.py <config> --cure --overwrite

Writes to <output>/<cure|nocure>/:
    results.csv      per SVE: index, sample, image, phi, cure state, E22, eps_f,
                     sigma_f, P_eff at the peak and at the end per contrast,
                     convergence, wall times
    permeation.csv   per SVE, increment and contrast: eps_xx, sigma_xx, d_max,
                     cracked fraction, P_xx, P_yy, CG iterations
    sve_<index>/fracture_curve.csv   eps_xx, eps_yy, sigma_xx, d_mean, d_max per increment
    sve_<index>/cure.h5|.xdmf, fracture.h5|.xdmf, permeation.h5|.xdmf
                     (pressure fluctuation and flux at ``field_contrast``, grad
                     along y), *_stats.npy
SVEs already in results.csv are skipped unless --overwrite.
"""

import argparse
import csv
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, cast

import numpy as np
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import utils.precision  # noqa: F401,E402 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from generation.instances import coarsen_labels, separate_instances  # noqa: E402
from materialmodels.assembly import assemble_pff_local_update  # noqa: E402
from materialmodels.base import PhaseFieldMaterial  # noqa: E402
from materialmodels.cure.card import build_cure_materials, build_cure_thermal, load_card  # noqa: E402
from materialmodels.factory import build_material  # noqa: E402
from materialmodels.tensors import mandel_to_tensor2, tensor2_to_mandel  # noqa: E402
from operators.green import build_freq_grid  # noqa: E402
from problems.cure import TRACTION_FREE, RVEHeat, cure_cycle, solve_cure  # noqa: E402
from problems.phasefield_fracture import (  # noqa: E402
    solve_phasefield_fracture, solve_phasefield_fracture_incremental)
from problems.transport import TransportIncrement  # noqa: E402
from problems.utils.loadcases import free_surface_control  # noqa: E402
from solvers.elliptic.scalar import ScalarTransportSolver  # noqa: E402
from utils.config import load_config  # noqa: E402
from utils.devices import configure_devices  # noqa: E402
from utils.io.stats import StatsTable  # noqa: E402
from utils.io.xdmf_writer import IncrementalWriter  # noqa: E402
from utils.monitor import add_log_level_argument, monitor_from  # noqa: E402

MATRIX, FIBER, INTERPHASE = 0, 1, 2


# ---- geometry ---------------------------------------------------------------

def gap_voxels(gcfg: dict, dx: float) -> int:
    """Minimum matrix voxels between fibers from ``fiber_gap_um`` (rounded up), dx in mm."""
    return int(np.ceil(float(gcfg.get("fiber_gap_um", 0.0)) * 1e-3 / dx - 1e-9))


def sve_geometry(labels: np.ndarray, gcfg: dict) -> tuple[np.ndarray, tuple, tuple]:
    """(phase (nx, ny) int, n, L [mm]) of one SVE window of fiber instance labels, see the
    module docstring."""
    f = int(gcfg.get("coarsen", 1))
    w = labels.shape[0]
    if w % f:
        raise ValueError(f"coarsen {f} does not divide the window of {w} px")
    dx = float(gcfg["window_um"]) * 1e-3 / (w // f)          # mm
    boundary = gcfg.get("boundary", "periodic")
    if boundary not in ("periodic", "mirrored"):
        raise ValueError(f"boundary must be periodic or mirrored, got {boundary!r}")
    # Mirrored: the copies only meet themselves at the mirror planes, so the window's
    # own (non-periodic) gaps carry over.
    labels = separate_instances(coarsen_labels(labels, f), gap_voxels(gcfg, dx),
                                periodic=boundary == "periodic")
    fiber = labels > 0
    if boundary == "mirrored":
        fiber = np.block([[fiber, fiber[:, ::-1]], [fiber[::-1, :], fiber[::-1, ::-1]]])
    phase = np.where(fiber, FIBER, MATRIX)
    t = float(gcfg.get("interphase_um", 0.0)) * 1e-3
    if t > 0:
        # Periodic distance: the tiled cell's center tile.
        dist = distance_transform_edt(~np.tile(fiber, (3, 3)))
        dist = np.asarray(dist)[fiber.shape[0]:2 * fiber.shape[0], fiber.shape[1]:2 * fiber.shape[1]]
        phase[(~fiber) & (dist * dx <= max(t, dx))] = INTERPHASE
    n = (*phase.shape, 1)
    return phase, n, (n[0] * dx, n[1] * dx, dx)


# ---- materials --------------------------------------------------------------

def fracture_materials(mcfgs: list[dict], l0: float) -> list[PhaseFieldMaterial]:
    """Materials per phase; ``strength`` [MPa] -> Gc from the AT2 strength at l0;
    ``Gc: matrix`` takes phase 0's Gc (an undamageable fiber, k_res 1, then no longer
    pins d near 0 within l0 of its surface)."""
    mcfgs = [dict(m) for m in mcfgs]
    for m in mcfgs:
        if "strength" in m:
            m["Gc"] = 3.0 * l0 * (16.0 * float(m.pop("strength")) / 9.0) ** 2 / float(m["E"])
    for m in mcfgs:
        if m.get("Gc") == "matrix":
            m["Gc"] = float(mcfgs[MATRIX]["Gc"])
    return [cast(PhaseFieldMaterial, build_material(m)) for m in mcfgs]


def residual_eigenstrain(materials, phase: jnp.ndarray, eps_res, sigma_res) -> jnp.ndarray:
    """eps* with C : (eps_res - <eps_res> - eps*) = sigma_res for the undamaged ``materials``."""
    Nv = phase.shape[0]
    _, C = assemble_pff_local_update(materials, phase)(eps_res, jnp.zeros(Nv))
    C6 = jnp.moveaxis(jnp.asarray(getattr(C, "C6", C)), -1, 0)              # (Nv, 6, 6)
    e6 = jnp.linalg.solve(C6, tensor2_to_mandel(sigma_res).T[..., None])[..., 0].T
    return eps_res - jnp.mean(eps_res, axis=-1)[:, :, None] - mandel_to_tensor2(e6)


# ---- stages -----------------------------------------------------------------

def run_cure(ccfg: dict, n, L, phase: np.ndarray, stem: Path, write: bool):
    """Final CureIncrement of the cure/cool-down; phase > 0 (interphase) cures as matrix."""
    values, _, _ = load_card(ccfg["card"])
    matrix, fiber = build_cure_materials(values, fiber_dir=[0.0, 0.0, 1.0])
    cycle = values["cure_cycle"] if ccfg.get("cycle", "card") == "card" else ccfg["cycle"]
    T_start = float(cycle["T_start"])
    times, temps = cure_cycle(T_start, cycle["segments"], dt=float(ccfg.get("dt", 5.0)),
                              max_dT=ccfg.get("max_dT"))
    ph = jnp.asarray((phase.reshape(-1) == FIBER).astype(np.int32))
    heat = None
    if ccfg.get("heat", False):
        resin_th, fiber_th = build_cure_thermal(values, matrix.tg)
        heat = RVEHeat(n, tuple(v * 1e-3 for v in L), ph, resin_th, fiber_th, fiber.elastic.fiber_dir)
    stats = StatsTable()
    writer = (IncrementalWriter(str(stem), grid_shape=n, grid_length=L,
                                static_fields={"phase": phase.reshape(n).astype(np.float32)})
              if write else nullcontext(None))
    with writer as w:
        results = solve_cure(
            n, L, ph, matrix, fiber, times, temps, T_start=T_start,
            alpha_start=float(ccfg.get("alpha_start", 0.0)), heat=heat, control=TRACTION_FREE,
            toler_lin=float(ccfg.get("toler_lin", 1e-8)), maxiter_lin=int(ccfg.get("maxiter_lin", 2000)),
            observers=[o for o in (w, stats) if o is not None])
    stats.write(stem.with_name(stem.name + "_stats.npy"))
    return results[-1].solution


class _Failed(Exception):
    """Raised by ``StopAfterFailure`` to end the load path."""


class StopAfterFailure:
    """Observer collecting the accepted increments; stops once <sigma_xx> fell below
    ``ratio`` times its peak (the cell has failed)."""

    def __init__(self, ratio: float):
        self.ratio, self.peak, self.results = ratio, -np.inf, []

    def __call__(self, result) -> None:
        # Host copy: kept on the device, 200 increments of 480^2 fields (~20 MB
        # each) filled a 4 GB GPU near the peak (3.9 GB at increment 153) and
        # slowed every solve ~7x before running out of memory.
        result = jax.device_get(result)
        self.results.append(result)
        sig = float(np.mean(result.solution.sigma[0, 0]))
        self.peak = max(self.peak, sig)
        if self.ratio > 0 and sig < self.ratio * self.peak:
            raise _Failed


def run_fracture(fcfg: dict, n, L, phase: np.ndarray, materials, l0: float, eps_star, stem: Path):
    """(step 0, accepted increments, unstable) of transverse tension. ``unstable``: the
    stepping gave up after an accepted increment, i.e. the crack ran through the cell
    within one load step (no converged post-peak state); the increments so far hold
    the peak."""
    ph = jnp.asarray(phase.reshape(-1))
    eps_xx = float(fcfg["eps_xx"])
    eps_bar = jnp.zeros((3, 3)).at[0, 0].set(eps_xx)
    control = free_surface_control(0, 0)
    scfg = fcfg.get("stepping", {})
    solver_kw: dict[str, Any] = dict(
        control=control, toler_lin=float(fcfg.get("toler_lin", 1e-6)),
        maxiter_cg=int(fcfg.get("maxiter_cg", 1000)), toler_helm=float(fcfg.get("toler_helm", 1e-4)),
        maxiter_helm=int(fcfg.get("maxiter_helm", 300)), eta=float(fcfg.get("eta", 0.0)),
        d_thres=float(fcfg.get("d_thres", 0.95)), toler_st_abs=float(fcfg.get("toler_st_abs", 1e-2)),
        toler_st_rel=float(fcfg.get("toler_st_rel", 1e-3)), maxiter_st=int(fcfg.get("maxiter_st", 200)),
        d_cap=float(fcfg.get("d_cap", 1.0)), eps_star=eps_star,
        toler_outer=None if fcfg.get("toler_outer") is None else float(fcfg["toler_outer"]))
    # Staggered accelerator (solvers.fixed_point.anderson): none | anderson | ngmres.
    accel_kw: dict[str, Any] = dict(
        accelerator=fcfg.get("accelerator"), accel_depth=int(fcfg.get("accel_depth", 5)),
        accel_beta=float(fcfg.get("accel_beta", 1.0)))
    Nv = ph.shape[0]
    # Step 0: the unloaded cell (the residual state, with any damage it causes).
    sol0 = solve_phasefield_fracture(n, L, ph, materials, jnp.zeros((3, 3)), l0, None,
                                     jnp.zeros(Nv), jnp.zeros(Nv), **solver_kw)
    stats = StatsTable(extra=lambda r: {"err_rel": float(r.solution.err_rel)})
    stop = StopAfterFailure(float(fcfg.get("stop_ratio", 0.1)))
    unstable = False
    with IncrementalWriter(str(stem), grid_shape=n, grid_length=L,
                           static_fields={"phase": phase.reshape(n).astype(np.float32)}) as w:
        w.write_increment(0, sol0.fields(n, L), time=0.0)
        try:
            solve_phasefield_fracture_incremental(
                n, L, ph, materials, eps_bar, l0, None, d_init=sol0.d, H_init=sol0.H,
                eps_init=sol0.eps, stepping=scfg.get("mode", "automatic"), dt_step=scfg.get("dt_step"),
                dt_init=float(scfg.get("dt_init", 0.05)), dt_min=float(scfg.get("dt_min", 1e-4)),
                dt_max=float(scfg.get("dt_max", 0.1)), factor_inc=float(scfg.get("factor_inc", 1.5)),
                factor_dec=float(scfg.get("factor_dec", 0.5)), max_cutbacks=int(scfg.get("max_cutbacks", 5)),
                max_steps=int(scfg.get("max_steps", 1000)), observers=[w, stats, stop],
                **accel_kw, **solver_kw)
        except _Failed:
            pass
        except RuntimeError as err:
            if not stop.results:
                raise
            unstable = True
            print(f"  fracture: unstable after increment {stop.results[-1].step} ({err}): "
                  "crack ran through within one load step, kept the increments so far")
    stats.write(stem.with_name(stem.name + "_stats.npy"))
    return sol0, stop.results, unstable


def permeation(pcfg: dict, n, L, phase: np.ndarray, steps: list[tuple[int, float, Any]],
               stem: Path) -> list[dict]:
    """Rows of P_xx, P_yy per (increment, contrast); fields at ``field_contrast`` along y."""
    contrasts = [float(c) for c in pcfg.get("contrasts", [1e2, 1e4, 1e6, 1e8])]
    field_contrast = float(pcfg.get("field_contrast", max(contrasts)))
    d_cr = float(pcfg.get("d_cr", 0.9))
    P_phase = np.array([1.0, float(pcfg.get("P_fiber", 0.0)), float(pcfg.get("P_interphase", 1.0))])
    P_phase = jnp.asarray(P_phase[phase.reshape(-1)])
    solver = ScalarTransportSolver(n, build_freq_grid(n, L), None,
                                   float(pcfg.get("toler_lin", 1e-8)), int(pcfg.get("maxiter", 5000)))
    eye = jnp.eye(3)
    rows = []
    with IncrementalWriter(str(stem), grid_shape=n, grid_length=L,
                           static_fields={"phase": phase.reshape(n).astype(np.float32)}) as w:
        for step, eps_xx, sol in steps:
            h = (sol.d >= d_cr).astype(P_phase.dtype)
            for c in contrasts:
                K = ((1.0 - h) * P_phase + h * c)[None, None, :] * eye[:, :, None]
                row = {"step": step, "eps_xx": eps_xx, "sigma_xx": float(jnp.mean(sol.sigma[0, 0])),
                       "d_max": float(jnp.max(sol.d)), "cracked": float(jnp.mean(h)), "contrast": c}
                for j, ax in ((0, "x"), (1, "y")):
                    s = solver.solve(K, eye[j])
                    row[f"P_{ax}{ax}"] = float(-jnp.mean(s.flux[j]))
                    row[f"iter_{ax}"] = int(s.status.iterations)
                    row[f"converged_{ax}"] = bool(s.status.converged)
                    if c == field_contrast and j == 1:
                        w.write_increment(step, TransportIncrement(s, "pressure", "p").fields(n, L),
                                          time=eps_xx)
                rows.append(row)
    return rows


# ---- driver -----------------------------------------------------------------

def peak(results) -> dict:
    """E22 from the first increment, eps_f and sigma_f at the peak of <sigma_xx>."""
    eps = np.array([float(r.solution.eps_bar[0, 0]) for r in results])
    sig = np.array([float(jnp.mean(r.solution.sigma[0, 0])) for r in results])
    k = int(np.argmax(sig))
    return {"E22": sig[0] / eps[0], "eps_f": eps[k], "sigma_f": sig[k], "peak_step": results[k].step,
            "peak_interior": k < len(results) - 1}


def write_curve(path: Path, sol0, results) -> None:
    """Homogenized response per increment, step 0 included."""
    rows = []
    for step, sol in [(0, sol0)] + [(r.step, r.solution) for r in results]:
        rows.append({"step": step, "eps_xx": float(jnp.mean(sol.eps[0, 0])),
                     "eps_yy": float(jnp.mean(sol.eps[1, 1])), "sigma_xx": float(jnp.mean(sol.sigma[0, 0])),
                     "d_mean": float(jnp.mean(sol.d)), "d_max": float(jnp.max(sol.d)),
                     "staggered_iterations": int(sol.staggered.iterations)})
    with path.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def select(cfg_select, n_total: int) -> list[int]:
    if cfg_select in (None, "all"):
        return list(range(n_total))
    if isinstance(cfg_select, str):
        return [int(v) for v in np.loadtxt(cfg_select, dtype=int, ndmin=1)]
    return [int(v) for v in cfg_select]


def done_indices(path: Path) -> set[int]:
    if not path.exists():
        return set()
    with path.open() as f:
        return {int(r["index"]) for r in csv.DictReader(f)}


def append_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    new = not path.exists()
    with path.open("a", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            wr.writeheader()
        wr.writerows(rows)


def main() -> int:
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    p.add_argument("config", type=Path)
    p.add_argument("--cure", action=argparse.BooleanOptionalAction, default=None,
                   help="cure residual stresses (default: the config's cure.enabled)")
    p.add_argument("--permeation", action=argparse.BooleanOptionalAction, default=None,
                   help="permeation stage (default: the config's permeation.enabled)")
    p.add_argument("--indices", type=int, nargs="+", help="SVE indices (default: the config's select)")
    p.add_argument("--overwrite", action="store_true", help="redo SVEs already in results.csv")
    p.add_argument("--output", type=Path,
                   help="output folder (default: the config's output), e.g. for a float32 run")
    add_log_level_argument(p)
    args = p.parse_args()

    cfg = load_config(args.config)
    gcfg, ccfg, fcfg = cfg["geometry"], cfg.get("cure", {}), cfg["fracture"]
    pcfg = cfg.get("permeation", {})
    with_cure = bool(ccfg.get("enabled", False)) if args.cure is None else args.cure
    pcfg_on = bool(pcfg.get("enabled", True)) if args.permeation is None else args.permeation

    ens = np.load(cfg["ensemble"])
    if "labels" not in ens:
        sys.exit(f"{cfg['ensemble']} has no fiber instance labels: rerun spr_active_learning.py "
                 "(--recompute)")
    windows, phis = ens["labels"], ens["phi"]
    indices = args.indices if args.indices else select(cfg.get("select", "all"), len(windows))
    out = (args.output or Path(cfg["output"])) / ("cure" if with_cure else "nocure")
    out.mkdir(parents=True, exist_ok=True)
    results_csv, perm_csv = out / "results.csv", out / "permeation.csv"
    skip = set() if args.overwrite else done_indices(results_csv)
    todo = [k for k in indices if k not in skip]

    _, n, L = sve_geometry(windows[indices[0]], gcfg)
    dx = L[0] / n[0]
    l0 = float(fcfg["l0_dx"]) * dx if "l0_dx" in fcfg else float(fcfg["l0"])
    materials = fracture_materials(fcfg["materials"], l0)
    print(f"Config : {args.config}")
    print(f"Grid   : {n}  dx = {1e3 * dx:.3f} um  L = {1e3 * L[0]:.1f} um  l0 = {1e3 * l0:.3f} um "
          f"({l0 / dx:.2f} dx)  boundary {gcfg.get('boundary', 'periodic')}  "
          f"fiber gap {float(gcfg.get('fiber_gap_um', 0.0))} um = {gap_voxels(gcfg, dx)} voxels")
    for i, m in enumerate(materials):
        print(f"  phase {i}: {m}  Gc = {m.Gc:.4g} N/mm  k_res = {m.k_res}")
    print(f"Cure   : {'on, ' + str(ccfg['card']) if with_cure else 'off'}   "
          f"permeation: {'on' if pcfg_on else 'off'}")
    print(f"SVEs   : {len(todo)} to run of {len(indices)} selected ({len(indices) - len(todo)} done)  -> {out}")
    print(f"Devices: {configure_devices(cfg, n)}")

    failed = 0
    for i, k in enumerate(todo, 1):
        phase, n_k, L_k = sve_geometry(windows[k], gcfg)
        assert n_k == n, f"SVE {k}: grid {n_k} differs from {n}"
        sdir = out / f"sve_{k:04d}"
        sdir.mkdir(exist_ok=True)
        print(f"\n[{i}/{len(todo)}] SVE {k}  {ens['sample'][k]}  {ens['image'][k]}  "
              f"phi = {phis[k]:.3f} (grid {np.mean(phase == FIBER):.3f}, "
              f"interphase {np.mean(phase == INTERPHASE):.3f})")
        row: dict[str, Any] = {"index": k, "sample": str(ens["sample"][k]), "image": str(ens["image"][k]),
                               "phi": float(phis[k]), "phi_grid": float(np.mean(phase == FIBER)),
                               "cure": with_cure}
        with monitor_from(cfg, args.log_level):
            eps_star = None
            t0 = time.perf_counter()
            if with_cure:
                cure = run_cure(ccfg, n, L, phase, sdir / "cure", bool(ccfg.get("write_fields", True)))
                macro = cure.macroscopic()
                eps_star = residual_eigenstrain(materials, jnp.asarray(phase.reshape(-1)), cure.eps, cure.sigma)
                row.update(cure_converged=bool(cure.converged), alpha=macro["alpha"],
                           residual_mises_mean=macro["matrix_mises_mean"],
                           residual_mises_max=macro["matrix_mises_max"],
                           residual_hydro_max=macro["matrix_hydro_max"])
                print(f"  cure   : alpha {macro['alpha']:.3f}  matrix von Mises mean/max "
                      f"{macro['matrix_mises_mean']:.1f}/{macro['matrix_mises_max']:.1f} MPa  "
                      f"{time.perf_counter() - t0:.0f} s")
            row["wall_cure"] = time.perf_counter() - t0

            t0 = time.perf_counter()
            sol0, results, unstable = run_fracture(fcfg, n, L, phase, materials, l0, eps_star, sdir / "fracture")
            row["wall_fracture"] = time.perf_counter() - t0
            pk = peak(results)
            write_curve(sdir / "fracture_curve.csv", sol0, results)
            converged = all(bool(r.solution.converged) for r in results)
            row.update(d_max_0=float(jnp.max(sol0.d)), increments=len(results),
                       fracture_converged=converged, fracture_unstable=unstable,
                       t_final=float(results[-1].t), **pk)
            failed += not converged
            print(f"  fracture: E22 {pk['E22']:.0f} MPa  eps_f {pk['eps_f']:.4g}  sigma_f "
                  f"{pk['sigma_f']:.1f} MPa  ({len(results)} increments, d_max at step 0 "
                  f"{row['d_max_0']:.3f}, {row['wall_fracture']:.0f} s)"
                  + ("  (unstable: peak = last accepted increment)" if unstable
                     else "" if pk["peak_interior"] else "  !! peak at the last increment: raise eps_xx"))

            if pcfg_on:
                t0 = time.perf_counter()
                steps = [(0, 0.0, sol0)] + [(r.step, float(r.solution.eps_bar[0, 0]), r.solution)
                                            for r in results]
                prow = permeation(pcfg, n, L, phase, steps, sdir / "permeation")
                row["wall_permeation"] = time.perf_counter() - t0
                for c in dict.fromkeys(r["contrast"] for r in prow):
                    at = {r["step"]: r for r in prow if r["contrast"] == c}
                    tag = f"{c:.0e}".replace("+0", "").replace("+", "")
                    for ax in ("xx", "yy"):
                        row[f"P_{ax}_peak_{tag}"] = at[pk["peak_step"]][f"P_{ax}"]
                        row[f"P_{ax}_end_{tag}"] = at[results[-1].step][f"P_{ax}"]
                append_rows(perm_csv, [{"index": k, **r} for r in prow])
                last = [r for r in prow if r["step"] == results[-1].step]
                print("  permeation at the end: " + "  ".join(
                    f"{r['contrast']:.0e}: P_xx {r['P_xx']:.3g} P_yy {r['P_yy']:.3g}" for r in last))
        append_rows(results_csv, [row])

    print(f"\n-> {results_csv}" + (f", {perm_csv}" if pcfg_on else "") + f"  ({failed} not converged)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
