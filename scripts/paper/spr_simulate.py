"""
Simulation chain of the paper's application study, per micrograph SVE:
optional cure -> transverse tension with phase-field fracture. The damage-dependent
permeation runs afterwards on the stored increments: scripts/paper/spr_permeation.py.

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

    python scripts/paper/spr_simulate.py configs/simulation/spr_simulate.yaml
    python scripts/paper/spr_simulate.py <config> --no-cure --indices 0 17 401
    python scripts/paper/spr_simulate.py <config> --cure --overwrite
    python scripts/paper/spr_simulate.py <config> --cure-only --indices 348   # residual state only
    JAX_ENABLE_X64=0 python scripts/paper/spr_simulate.py <config> --cure --reuse-cure   # fracture in float32

Precision: the cure needs float64 (its first step with stress does not converge in float32),
the fracture also runs in float32 (measured: 3.2 times faster, strength within the scatter of two
float64 runs). The precision is one per process, hence two calls for the mixed chain: --cure-only
in float64 stores the residual state, --reuse-cure with JAX_ENABLE_X64=0 loads it.

Writes to <output>/<cure|nocure>/:
    results.csv      per SVE: index, sample, image, phi, cure state, E22, eps_f,
                     sigma_f, convergence, wall times
    sve_<index>/fracture_curve.csv   eps_xx, eps_yy, sigma_xx (from step 0: without the cure
                     residual mean stress), sigma_xx_total, d_mean, d_max per increment
    sve_<index>/cure.h5|.xdmf, fracture.h5|.xdmf, *_stats.npy
    sve_<index>/cure_state.npz       eigenstrain of the cured cell and the cure numbers (--reuse-cure)
    cure_results.csv                 the rows of --cure-only runs
SVEs already in results.csv (--cure-only: cure_results.csv) are skipped unless --overwrite.
A cure that did not converge ends the SVE: no fracture on that state, no row.
"""

import argparse
import csv
import fcntl
import shutil
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, cast

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import fftjax.utils.precision  # noqa: F401,E402 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)
import jax.numpy as jnp  # noqa: E402

from fftjax.generation.sve import FIBER, INTERPHASE, MATRIX, gap_voxels, select_indices, sve_geometry  # noqa: E402
from fftjax.materialmodels.assembly import assemble_pff_local_update  # noqa: E402
from fftjax.materialmodels.base import PhaseFieldMaterial  # noqa: E402
from fftjax.materialmodels.cure.card import build_cure_materials, build_cure_thermal, load_card  # noqa: E402
from fftjax.materialmodels.factory import build_material  # noqa: E402
from fftjax.materialmodels.tensors import mandel_to_tensor2, tensor2_to_mandel  # noqa: E402
from fftjax.problems.cure import TRACTION_FREE, RVEHeat, cure_cycle, solve_cure  # noqa: E402
from fftjax.problems.phasefield_fracture import (  # noqa: E402
    solve_phasefield_fracture, solve_phasefield_fracture_incremental)
from fftjax.problems.utils.loadcases import free_surface_control  # noqa: E402
from fftjax.utils.config import config_maxiter_lin, load_config  # noqa: E402
from fftjax.utils.devices import configure_devices  # noqa: E402
from fftjax.utils.io.stats import StatsTable  # noqa: E402
from fftjax.utils.io.xdmf_writer import IncrementalWriter  # noqa: E402
from fftjax.utils.monitor import add_log_level_argument, monitor_from  # noqa: E402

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

def writer_options(cfg: dict) -> dict:
    """IncrementalWriter options of the ``fields`` block: write_every (the last increment
    is always written), dtype on disk, compression."""
    f = cfg.get("fields", {})
    return {"write_every": int(f.get("write_every", 1)), "dtype": f.get("dtype"),
            "compression": f.get("compression", "gzip")}


def run_cure(ccfg: dict, n, L, phase: np.ndarray, stem: Path, write: bool, wkw: dict):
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
                                static_fields={"phase": phase.reshape(n).astype(np.float32)}, **wkw)
              if write else nullcontext(None))
    with writer as w:
        results = solve_cure(
            n, L, ph, matrix, fiber, times, temps, T_start=T_start,
            alpha_start=float(ccfg.get("alpha_start", 0.0)), heat=heat, control=TRACTION_FREE,
            toler_lin=float(ccfg.get("toler_lin", 1e-8)), maxiter_lin=config_maxiter_lin(ccfg, 2000),
            toler_nr=float(ccfg.get("toler_nr", 1e-6)),
            observers=[o for o in (w, stats) if o is not None])
    stats.write(stem.with_name(stem.name + "_stats.npy"))
    return results[-1].solution


CURE_ROW = ("cure_converged", "alpha", "Tg", "E_matrix", "residual_mises_mean", "residual_mises_max",
            "residual_hydro_max", "wall_cure")


def save_cure_state(path: Path, eps_star, row: dict) -> None:
    """The cured cell as the fracture takes it: eigenstrain (3, 3, Nv) and the cure numbers."""
    np.savez_compressed(path, eps_star=np.asarray(eps_star), **{c: row[c] for c in CURE_ROW})


def load_cure_state(path: Path) -> tuple[jnp.ndarray, dict]:
    with np.load(path) as f:
        return jnp.asarray(f["eps_star"]), {c: f[c].item() for c in CURE_ROW}


class _Failed(Exception):
    """Raised by ``StopAfterFailure`` to end the load path."""


def increment_scalars(step: int, t: float, sol) -> dict:
    """The homogenized numbers of one increment that the curve and the peak need."""
    return {"step": int(step), "t": float(t), "eps_bar_xx": float(sol.eps_bar[0, 0]),
            "eps_xx": float(jnp.mean(sol.eps[0, 0])), "eps_yy": float(jnp.mean(sol.eps[1, 1])),
            "sigma_xx": float(jnp.mean(sol.sigma[0, 0])),
            "d_mean": float(jnp.mean(sol.d)), "d_max": float(jnp.max(sol.d)),
            "staggered_iterations": int(sol.staggered.iterations), "converged": bool(sol.converged)}


class StopAfterFailure:
    """Observer collecting the accepted increments; stops once <sigma_xx> fell below
    ``ratio`` times its peak (the cell has failed), or once the strain exceeds
    ``strain_ratio`` times the strain at the peak (a cell failing in steps keeps a small
    load over a long strain range; 0 = off). Stress and strain count from ``sig0`` and
    ``eps0``, the unloaded cell: the cure residual stress makes the first increments
    slightly compressive, and a negative peak would end the path at once."""

    def __init__(self, ratio: float, sig0: float = 0.0, strain_ratio: float = 0.0, eps0: float = 0.0):
        self.ratio, self.sig0, self.peak, self.results = ratio, sig0, 0.0, []
        self.strain_ratio, self.eps0, self.eps_peak = strain_ratio, eps0, 0.0

    def __call__(self, result) -> None:
        # Scalars only. The fields are on disk (IncrementalWriter). Kept on the device,
        # 200 increments of 480^2 fields filled a 4 GB GPU; kept on the host at 576^2,
        # a few hundred increments of a long post-peak tail filled 32 GB (OOM kill,
        # sensitivity job 4682753).
        rec = increment_scalars(result.step, result.t, result.solution)
        self.results.append(rec)
        sig, eps = rec["sigma_xx"] - self.sig0, rec["eps_bar_xx"] - self.eps0
        if sig > self.peak:
            self.peak, self.eps_peak = sig, eps
        if self.ratio > 0 and self.peak > 0.0 and sig < self.ratio * self.peak:
            raise _Failed
        if self.strain_ratio > 0 and self.eps_peak > 0.0 and eps > self.strain_ratio * self.eps_peak:
            raise _Failed


def run_fracture(fcfg: dict, n, L, phase: np.ndarray, materials, l0: float, eps_star, stem: Path, wkw: dict):
    """(step 0, accepted increments, unstable) of transverse tension. ``unstable``: the
    stepping gave up after an accepted increment, i.e. the crack ran through the cell
    within one load step (no converged post-peak state); the increments so far hold
    the peak."""
    ph = jnp.asarray(phase.reshape(-1))
    eps_xx = float(fcfg["eps_xx"])
    eps_bar = jnp.zeros((3, 3)).at[0, 0].set(eps_xx)
    # free_surface: only eps_xx driven, the rest traction-free (mixed BC, outer loop);
    # strain: every eps_bar component prescribed (eps_yy = 0: laterally constrained).
    mode = fcfg.get("control", "free_surface")
    if mode not in ("free_surface", "strain"):
        raise ValueError(f"fracture.control must be free_surface or strain, got {mode!r}")
    control = free_surface_control(0, 0) if mode == "free_surface" else None
    scfg = fcfg.get("stepping", {})
    solver_kw: dict[str, Any] = dict(
        control=control, toler_lin=float(fcfg.get("toler_lin", 1e-6)),
        maxiter_lin=config_maxiter_lin(fcfg, 1000), toler_helm=float(fcfg.get("toler_helm", 1e-4)),
        toler_helm_abs=float(fcfg.get("toler_helm_abs", 0.0)),
        maxiter_helm=int(fcfg.get("maxiter_helm", 300)), eta=float(fcfg.get("eta", 0.0)),
        d_thres=float(fcfg.get("d_thres", 0.95)), toler_st_abs=float(fcfg.get("toler_st_abs", 1e-2)),
        toler_st_rel=float(fcfg.get("toler_st_rel", 1e-3)), maxiter_st=int(fcfg.get("maxiter_st", 200)),
        rise_abort=int(fcfg.get("rise_abort", 0)),
        warm_start=bool(fcfg.get("warm_start", False)),
        accel_outer=bool(fcfg.get("accel_outer", False)),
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
    stop = StopAfterFailure(float(fcfg.get("stop_ratio", 0.1)), float(jnp.mean(sol0.sigma[0, 0])),
                            float(fcfg.get("stop_strain_ratio", 0.0)), float(jnp.mean(sol0.eps[0, 0])))
    unstable = False
    with IncrementalWriter(str(stem), grid_shape=n, grid_length=L,
                           static_fields={"phase": phase.reshape(n).astype(np.float32)}, **wkw) as w:
        w.write_increment(0, sol0.fields(n, L), time=0.0)
        try:
            solve_phasefield_fracture_incremental(
                n, L, ph, materials, eps_bar, l0, None, d_init=sol0.d, H_init=sol0.H,
                eps_init=sol0.eps, stepping=scfg.get("mode", "automatic"), dt_step=scfg.get("dt_step"),
                dt_init=float(scfg.get("dt_init", 0.05)), dt_min=float(scfg.get("dt_min", 1e-4)),
                dt_max=float(scfg.get("dt_max", 0.1)), factor_inc=float(scfg.get("factor_inc", 1.5)),
                factor_dec=float(scfg.get("factor_dec", 0.5)), max_cutbacks=int(scfg.get("max_cutbacks", 5)),
                max_steps=int(scfg.get("max_steps", 1000)), observers=[w, stats, stop],
                snap_maxiter_st=int(fcfg.get("snap_maxiter_st", 0)),
                **accel_kw, **solver_kw)
        except _Failed:
            pass
        except RuntimeError as err:
            if not stop.results:
                raise
            unstable = True
            print(f"  fracture: unstable after increment {stop.results[-1]['step']} ({err}): "
                  "crack ran through within one load step, kept the increments so far")
    stats.write(stem.with_name(stem.name + "_stats.npy"))
    return sol0, stop.results, unstable


# ---- driver -----------------------------------------------------------------

def load_curve(sol0, results) -> tuple[np.ndarray, np.ndarray]:
    """(eps_xx, sigma_xx) of the accepted increments, counted from step 0: the cure
    residual stress leaves a mean stress in the unloaded cell that is no load response."""
    eps = np.array([r["eps_bar_xx"] for r in results])
    sig = np.array([r["sigma_xx"] for r in results])
    return eps - float(jnp.mean(sol0.eps[0, 0])), sig - float(jnp.mean(sol0.sigma[0, 0]))


def initial_stiffness(eps: np.ndarray, sig: np.ndarray, frac: float = 0.25) -> float:
    """Slope of a line fit (free intercept) over the increments up to ``frac`` of the
    peak strain. Not the secant of the first increment: a crack that the residual
    stress opens there releases stress over a tiny strain step (E22 = -2e5 MPa seen)."""
    m = eps <= frac * eps[int(np.argmax(sig))]
    if m.sum() < 2:
        m = np.arange(len(eps)) < 2
    if m.sum() < 2:
        return float(sig[0] / eps[0])
    return float(np.polyfit(eps[m], sig[m], 1)[0])


def peak(sol0, results) -> dict:
    """E22 from the early load curve, eps_f and sigma_f at its peak (see ``load_curve``)."""
    eps, sig = load_curve(sol0, results)
    k = int(np.argmax(sig))
    return {"E22": initial_stiffness(eps, sig), "eps_f": eps[k], "sigma_f": sig[k],
            "peak_step": results[k]["step"],
            "peak_interior": k < len(results) - 1}


def write_curve(path: Path, sol0, results) -> None:
    """Homogenized response per increment, step 0 included. ``sigma_xx`` counts from
    step 0 (the load response), ``sigma_xx_total`` is the mean stress as solved."""
    rows = []
    sig0 = float(jnp.mean(sol0.sigma[0, 0]))
    for r in [increment_scalars(0, 0.0, sol0)] + list(results):
        rows.append({"step": r["step"], "eps_xx": r["eps_xx"], "eps_yy": r["eps_yy"],
                     "sigma_xx": r["sigma_xx"] - sig0, "sigma_xx_total": r["sigma_xx"],
                     "d_mean": r["d_mean"], "d_max": r["d_max"],
                     "staggered_iterations": r["staggered_iterations"]})
    with path.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def done_indices(path: Path) -> set[int]:
    if not path.exists():
        return set()
    with path.open() as f:
        return {int(r["index"]) for r in csv.DictReader(f)}


def append_rows(path: Path, rows: list[dict]) -> None:
    """Append under an exclusive lock: several processes may write one results.csv
    (spr_active_learning_paired.py runs SVEs of a case side by side)."""
    if not rows:
        return
    with path.open("a", newline="") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        if f.tell() == 0:
            wr.writeheader()
        wr.writerows(rows)


def main() -> int:
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    p.add_argument("config", type=Path)
    p.add_argument("--cure", action=argparse.BooleanOptionalAction, default=None,
                   help="cure residual stresses (default: the config's cure.enabled)")
    p.add_argument("--cure-only", action="store_true", help="stop after the cure: residual state only, no fracture")
    p.add_argument("--reuse-cure", action="store_true",
                   help="take sve_<index>/cure_state.npz of an earlier run where it exists, e.g. a float64 "
                        "--cure-only before a float32 fracture")
    p.add_argument("--indices", type=int, nargs="+", help="SVE indices (default: the config's select)")
    p.add_argument("--overwrite", action="store_true", help="redo SVEs already in results.csv")
    p.add_argument("--output", type=Path,
                   help="output folder (default: the config's output), e.g. for a float32 run")
    add_log_level_argument(p)
    args = p.parse_args()

    cfg = load_config(args.config)
    gcfg, ccfg, fcfg = cfg["geometry"], cfg.get("cure", {}), cfg["fracture"]
    wkw = writer_options(cfg)
    with_cure = bool(ccfg.get("enabled", False)) if args.cure is None else args.cure
    if args.cure_only and not with_cure:
        sys.exit("--cure-only needs the cure (cure.enabled or --cure)")

    ens = np.load(cfg["ensemble"])
    if "labels" not in ens:
        sys.exit(f"{cfg['ensemble']} has no fiber instance labels: rerun spr_active_learning.py "
                 "(--recompute)")
    windows, phis = ens["labels"], ens["phi"]
    indices = args.indices if args.indices else select_indices(cfg.get("select", "all"), len(windows))
    out = (args.output or Path(cfg["output"])) / ("cure" if with_cure else "nocure")
    out.mkdir(parents=True, exist_ok=True)
    # The inputs of the run next to its results: the config and, with the cure, the card.
    for src in [args.config] + ([Path(ccfg["card"])] if with_cure else []):
        if src.resolve() != (out.parent / src.name).resolve():
            shutil.copy2(src, out.parent / src.name)
    results_csv = out / ("cure_results.csv" if args.cure_only else "results.csv")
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
    print(f"Cure   : {'on, ' + str(ccfg['card']) if with_cure else 'off'}")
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
            state = sdir / "cure_state.npz"
            if with_cure and args.reuse_cure and state.exists():
                eps_star, cure_row = load_cure_state(state)
                row.update(cure_row)
                print(f"  cure   : state of {state}  alpha {cure_row['alpha']:.3f}  Tg {cure_row['Tg']:.1f} degC  "
                      f"matrix von Mises mean/max {cure_row['residual_mises_mean']:.1f}/"
                      f"{cure_row['residual_mises_max']:.1f} MPa")
            elif with_cure:
                cure = run_cure(ccfg, n, L, phase, sdir / "cure", bool(ccfg.get("write_fields", True)), wkw)
                macro = cure.macroscopic()
                eps_star = residual_eigenstrain(materials, jnp.asarray(phase.reshape(-1)), cure.eps, cure.sigma)
                row.update(cure_converged=bool(cure.converged), alpha=macro["alpha"],
                           Tg=macro["Tg"], E_matrix=macro["E_matrix"],
                           residual_mises_mean=macro["matrix_mises_mean"],
                           residual_mises_max=macro["matrix_mises_max"],
                           residual_hydro_max=macro["matrix_hydro_max"])
                print(f"  cure   : alpha {macro['alpha']:.3f}  Tg {macro['Tg']:.1f} degC  "
                      f"E_matrix {macro['E_matrix']:.0f} MPa  matrix von Mises mean/max "
                      f"{macro['matrix_mises_mean']:.1f}/{macro['matrix_mises_max']:.1f} MPa  "
                      f"{time.perf_counter() - t0:.0f} s")
                if not row["cure_converged"]:
                    print("  cure   : NOT converged, no fracture on this state")
                    failed += 1
                    continue
                row["wall_cure"] = time.perf_counter() - t0
                save_cure_state(state, eps_star, row)
            row.setdefault("wall_cure", time.perf_counter() - t0)
            if args.cure_only:
                append_rows(results_csv, [row])
                continue

            t0 = time.perf_counter()
            sol0, results, unstable = run_fracture(fcfg, n, L, phase, materials, l0, eps_star, sdir / "fracture", wkw)
            row["wall_fracture"] = time.perf_counter() - t0
            pk = peak(sol0, results)
            write_curve(sdir / "fracture_curve.csv", sol0, results)
            converged = all(r["converged"] for r in results)
            row.update(d_max_0=float(jnp.max(sol0.d)), increments=len(results),
                       fracture_converged=converged, fracture_unstable=unstable,
                       t_final=results[-1]["t"], **pk)
            failed += not converged
            print(f"  fracture: E22 {pk['E22']:.0f} MPa  eps_f {pk['eps_f']:.4g}  sigma_f "
                  f"{pk['sigma_f']:.1f} MPa  ({len(results)} increments, d_max at step 0 "
                  f"{row['d_max_0']:.3f}, {row['wall_fracture']:.0f} s)"
                  + ("  (unstable: peak = last accepted increment)" if unstable
                     else "" if pk["peak_interior"] else "  !! peak at the last increment: raise eps_xx"))

        append_rows(results_csv, [row])

    print(f"\n-> {results_csv}  ({failed} not converged)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
