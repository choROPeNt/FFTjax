"""
PFF benchmark: mode-I tension and/or mode-II shear on a single edge notch
plate, phase-field fracture (AT2 model). Combines what were pff_tension.py
and pff_shear.py -- same geometry/material/PFF setup, only the applied
macroscopic strain (and hence output jobname/reference file) differs.

Reference
---------
    Schneider & Kästner (2025)  https://doi.org/10.1111/ffe.14553

Domain      : 250 × 250 × 1 voxels,  L = [50, 50, 0.2] mm
Material    : steel  E = 210 GPa,  ν = 0.3
PFF params  : l₀ = 1.0 mm,  Gc = 2.7 MPa·mm
Pre-crack   : x ∈ [5, 15) mm  (i=[25,75) at 250² grid),  y = 125 (centre)
Load        : 100 equal increments, ramped to
    tension -- εxx → 1.11e-3   (pure-strain BC, ε₁₁ = ε₃₃ = 0)
    shear   -- εxy = εyx → 1.0e-3

Staggered scheme per increment -- see problems.phasefield_fracture.solve_phasefield_fracture's
docstring. Load-stepping is problems.phasefield_fracture.solve_phasefield_fracture_incremental
with stepping="fixed", dt_step=0.01 -- the original two scripts' hand-rolled
cutback loop was dead code (dt_min == dt_max == dt_init made every
"cutback" clip straight back to the same dt), equivalent to solve_fixed's
plain raise-on-first-non-convergence.

``--loading`` selects which case(s) to run:
    tension  -- only the mode-I case
    shear    -- only the mode-II case
    both (default) -- run both, one after the other

``--solvers`` selects which mechanical-solver configuration(s) of
SOLVER_CONFIGS below to run for each selected loading case -- same
(label, formulation, scheme) pattern as benchmark_3/elastic_solve.py's
SOLVER_CONFIGS, now exercising problems.phasefield_fracture.solve_phasefield_fracture's
formulation="fourier_galerkin" support alongside lippmann_schwinger (rotated
and standard) and displacement:
    all (default) -- every configured solver, sequentially
    a comma-separated subset of labels, e.g. --solvers ls_rotated,galerkin

Every selected (loading, solver) pair is a full independent 100-step
staggered solve -- nothing is shared across solvers beyond the common
geometry/material setup below. For each loading case, once all its solvers
have run, every solver's stress-strain curve is plotted together against
the reference curve on one combined figure, and a timing/summary table is
printed and written to CSV.

Not jax.vmap'd over loading cases or solvers: both solve_phasefield_fracture's
staggered loop (break on convergence) and solve_fixed's load-stepping loop
(raise on non-convergence) are Python-level control flow over *traced*
convergence values -- vmap requires every batch lane to take the same code
path on different data, but different loadings/solvers can genuinely need a
different number of staggered iterations or fail to converge at a different
step. Batching them would need the staggered/stepping loops rewritten around
lax.while_loop/lax.cond with a fixed iteration budget -- out of scope here;
this script just runs every combination sequentially in one invocation.

Usage
-----
    python benchmark/benchmark_4/pff_single_notch.py
    python benchmark/benchmark_4/pff_single_notch.py --loading tension
    python benchmark/benchmark_4/pff_single_notch.py --loading shear
    python benchmark/benchmark_4/pff_single_notch.py --solvers ls_rotated,galerkin
    python benchmark/benchmark_4/pff_single_notch.py --out output/benchmark/benchmark_4/gpu
    sbatch benchmark/benchmark_4/benchmark_4.slurm     # CPU, CPU-sharded and GPU runs
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import sys
sys.path.insert(0, "src")

import argparse
import csv
import time
import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)
import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fftjax.utils.plotting import save_figure, use_style
use_style()
import numpy as np


from fftjax.materialmodels.phasefield.isotropic    import PhaseFieldIsotropic
from fftjax.post.fields                            import homogenize
from fftjax.utils.io.xdmf_writer                   import IncrementalWriter
from fftjax.problems.phasefield_fracture           import solve_phasefield_fracture_incremental
from fftjax.utils.devices                          import describe

jax.config.update("jax_enable_x64", True)

# ── Grid (shared by both loading cases) ──────────────────────────────────────

n  = (250, 250, 1)
L  = (50.0, 50.0, 0.2)   # mm
Nv = int(np.prod(n))
dx = tuple(Li / ni for Li, ni in zip(L, n))

materials = [
    # PhaseFieldIsotropic (Amor split + AT2, autodiff tangent) rather than
    # plain LinearElasticIsotropic + degrade_stiffness_field -- this
    # benchmark is this material's validation against the published
    # reference curve, see materialmodels/phasefield/isotropic.py.
    PhaseFieldIsotropic(E=210e3, nu=0.3, Gc=2.7, name="steel"),
    PhaseFieldIsotropic(E=1e-6*210e3,  nu=0.3, Gc=2.7,name="void"),
]

x_crack = (5.0, 15.0)   # mm: [start, end)
ms      = np.zeros(n, dtype=int)
j_crack = n[1] // 2
i_start = round(x_crack[0] / dx[0])
i_end   = round(x_crack[1] / dx[0])
ms[i_start:i_end, j_crack, :] = 1   # void (pre-crack)
phase   = jnp.array(ms.ravel())

l0 = 1.0        # mm  — phase-field length scale
Gc = 2.7        # MPa·mm  (= 2.7 N/mm, AT2 convention from reference)
d_thres = 0.95  # hybrid irreversibility threshold (Steinke & Kaliske 2019)

# Inner solves: relative CG residual |r|/|b| (solvers.krylov.cg). Schneider &
# Kaestner (2025) give no numeric tolerance for the mechanics or phase-field
# solve ("standard routines of PETSc"): DAMASK spectral solver (PETSc NGMRES,
# defaults abs 1e-4 / rel 5e-4 on div(P)) with the iteration cap raised to 2000
# (Sec. 4.3); phase field by PETSc Anderson mixing at PETSc defaults. They state
# only the staggered tolerances, eps_a = 1e-2 and eps_r = 1e-3 for the FEM
# comparison (Sec. 4.1), matched by toler_st_* below. The inner solves are set
# two orders below toler_st_rel so their error does not pollute the staggered
# max|delta d| test. Was 1e-2 / 1e-3 (500 / 300 iterations) up to job 4657146.
# Override with --toler-lin / --toler-helm.
toler_lin, maxiter_lin     = 1e-5, 2000
toler_helm, maxiter_helm  = 1e-5, 1000
dt_step                   = 0.01   # 100 equal steps — see module docstring
toler_st_abs, toler_st_rel, maxiter_st = 1e-2, 1e-3, 200
eta = 1e-6   # damage-equation viscous regularisation (Fig. 3b, Schneider & Kästner 2025)

out_root_path = "output"
output = f"{out_root_path}/benchmark/benchmark_4"
write_fields, write_every = False, 1   # --write-fields / --write-every: fields (.h5/.xdmf)
here   = os.path.dirname(os.path.abspath(__file__))

LOADING_CASES = {
    "tension": dict(
        eps_goal=jnp.array([[0.0, 0.0, 0.0], [0.0, 1.11e-3, 0.0], [0.0, 0.0, 0.0]]),
        jobname="benchmark_pff_tension", ref_csv="ref_tension.csv",
        i=1, j=1, comp_label="eps_xx", stress_label="sig_xx",
        xlabel=r"$\bar{\varepsilon}_{xx}$", ylabel=r"$\bar{\sigma}_{xx}$ [MPa]",
        title="Mode-I tension — single edge notch plate",
    ),
    "shear": dict(
        eps_goal=jnp.array([[0.0, 1e-3, 0.0], [1e-3, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        jobname="benchmark_pff_shear", ref_csv="ref_shear.csv",
        i=0, j=1, comp_label="eps_xy", stress_label="sig_xy",
        xlabel=r"$\bar{\varepsilon}_{xy}$", ylabel=r"$\bar{\sigma}_{xy}$ [MPa]",
        title="Mode-II shear — single edge notch plate",
    ),
}

# (label, formulation, scheme) -- scheme selects GreenOperatorWillot vs.
# GreenOperatorBasic for "lippmann_schwinger", and the equivalent rotated vs.
# standard discretisation of the reference-medium-free projector for
# "fourier_galerkin" (operators.galerkin.GalerkinProjector); passed through
# unchanged for "displacement" too, where solve_phasefield_fracture ignores it. Mirrors
# benchmark_3/elastic_solve.py's SOLVER_CONFIGS.
SOLVER_CONFIGS: list[tuple[str, str, str]] = [
    ("ls_rotated",   "lippmann_schwinger", "rotated"),
    ("ls_standard",  "lippmann_schwinger", "standard"),
    ("displacement", "displacement",       "rotated"),
    ("galerkin",     "fourier_galerkin",   "rotated"),
]

# (i, j) tensor index -> the "xyz" letter pair _report's history dict rows
# actually key their eps_{..}/sig_{..} entries by (eps_xx, eps_yy, ..., eps_xy,
# ...) -- NOT "eps_11"/"eps_22"/etc. LOADING_CASES' own i/j are already given
# in i<=j order, so this always lands on a key the dict actually has.
_AXIS = "xyz"


def warm_up(case: dict, formulation: str, scheme: str) -> float:
    """
    One untimed increment at the first load step (eps_goal * dt_step), same
    solver path and settings as run_case, no output. Pays CUDA/cuFFT start-up
    and XLA compilation before the timed run; with the persistent compilation
    cache (main) that also covers the per-run jax.jit closures of the material
    kernels. Returns its wall time.
    """
    t0 = time.perf_counter()
    solve_phasefield_fracture_incremental(
        n, L, phase, materials, dt_step * case["eps_goal"], l0, Gc,
        jnp.zeros((Nv,)), jnp.zeros((Nv,)),
        stepping     = "single",
        formulation  = formulation,
        scheme       = scheme,
        toler_lin    = toler_lin, maxiter_lin=maxiter_lin,
        toler_helm   = toler_helm, maxiter_helm=maxiter_helm,
        eta          = eta, d_thres=d_thres,
        toler_st_abs = toler_st_abs, toler_st_rel=toler_st_rel, maxiter_st=maxiter_st,
    )
    return time.perf_counter() - t0


def run_case(name: str, case: dict, solver_label: str, formulation: str, scheme: str) -> list[dict]:
    print(f"\n=== {name}  [{solver_label}: formulation={formulation}, scheme={scheme}] ===")
    print(f"Grid     : {n}  (Nv = {Nv})   Domain: {L} mm")
    print(f"Crack    : x=[{x_crack[0]},{x_crack[1]}) mm  i=[{i_start},{i_end})  y={j_crack}  "
          f"({int((ms==1).sum())} voxels)")
    print(f"PFF      : l₀ = {l0} mm,  Gc = {Gc} MPa·mm  →  Gc/l₀ = {Gc/l0:.3g} MPa")
    print(f"Viscosity: η = {eta:.1e}  →  η/Δt = {eta/dt_step:.1e} MPa")

    i, j = int(case["i"]), int(case["j"])
    comp_label, stress_label = case["comp_label"], case["stress_label"]
    jobname = f"{case['jobname']}__{solver_label}"
    d_init = jnp.zeros((Nv,))
    H_init = jnp.zeros((Nv,))
    history: list[dict] = []

    print(f"{'step':>4} {'t':>6} {comp_label:>10} {stress_label + ' [MPa]':>13} "
          f"{'max(d)':>7} {'st':>3} {'err_abs':>9} {'err_rel':>9} "
          f"{'mech':>4} {'helm':>4} {'time [s]':>8}")

    def _report(r):
        sol = r.solution
        eps_bar, sigma_bar = homogenize(sol.eps, sol.sigma)
        conv_mech = bool(sol.mechanics.converged)
        conv_helm = bool(sol.damage.converged)
        print(
            f"{r.step:>4} {r.t:>6.3f} {float(eps_bar[i, j]):>10.2e} "
            f"{float(sigma_bar[i, j]):>13.2f} {float(jnp.max(sol.d)):>7.4f} "
            f"{sol.staggered.iterations:>3} {sol.staggered.residual:>9.1e} {sol.err_rel:>9.1e} "
            f"{'ok' if conv_mech else 'FAIL':>4} {'ok' if conv_helm else 'FAIL':>4} "
            f"{r.wall_time:>8.1f}"
        )
        history.append({
            "step": r.step, "time": float(r.t), "dt": float(r.dt),
            "eps_xx": float(eps_bar[0, 0]), "eps_yy": float(eps_bar[1, 1]),
            "eps_zz": float(eps_bar[2, 2]), "eps_xy": float(eps_bar[0, 1]),
            "eps_xz": float(eps_bar[0, 2]), "eps_yz": float(eps_bar[1, 2]),
            "sig_xx": float(sigma_bar[0, 0]), "sig_yy": float(sigma_bar[1, 1]),
            "sig_zz": float(sigma_bar[2, 2]), "sig_xy": float(sigma_bar[0, 1]),
            "sig_xz": float(sigma_bar[0, 2]), "sig_yz": float(sigma_bar[1, 2]),
            "max_d": float(jnp.max(sol.d)), "iter_st": sol.staggered.iterations,
            "err_abs": sol.staggered.residual, "err_rel": sol.err_rel,
            "converged_mech": conv_mech, "converged_helm": conv_helm,
            "wall_time_s": r.wall_time,
        })

    def solve(observers: list) -> None:
        solve_phasefield_fracture_incremental(
            n, L, phase, materials, case["eps_goal"], l0, Gc, d_init, H_init,
            stepping     = "fixed",
            dt_step      = dt_step,
            formulation  = formulation,
            scheme       = scheme,
            toler_lin    = toler_lin, maxiter_lin=maxiter_lin,
            toler_helm   = toler_helm, maxiter_helm=maxiter_helm,
            eta          = eta, d_thres=d_thres,
            toler_st_abs = toler_st_abs, toler_st_rel=toler_st_rel, maxiter_st=maxiter_st,
            observers    = observers,
        )

    if write_fields:
        static = {"phase": ms.astype(np.float32)}
        with IncrementalWriter(f"{output}/{jobname}", grid_shape=n, grid_length=L, static_fields=static,
                               write_every=write_every) as w:
            if write_every == 1:    # the undeformed state, for a complete time series
                w.write_increment(0, {
                    **static,
                    "displacement":      np.zeros((*n, 3), dtype=np.float64),
                    "strain":            np.zeros((*n, 6), dtype=np.float64),
                    "stress":            np.zeros((*n, 6), dtype=np.float64),
                    "von_mises":         np.zeros(n, dtype=np.float64),
                    "damage":            np.zeros(n, dtype=np.float64),
                    "strain_energy_pos": np.zeros(n, dtype=np.float64),
                }, time=0.0)
            solve([w, _report])
        print(f"Written → {output}/{jobname}.h5")
        print(f"          {output}/{jobname}.xdmf")
    else:
        solve([_report])

    csv_path = f"{output}/{jobname}_history.csv"
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    print(f"Written → {csv_path}")

    return history


# Distinct marker/colour per solver so the combined curves stay legible.
_SOLVER_STYLE = {
    "ls_rotated":   dict(color="tab:blue",   marker="o"),
    "ls_standard":  dict(color="tab:orange", marker="s"),
    "displacement": dict(color="tab:green",  marker="^"),
    "galerkin":     dict(color="tab:red",    marker="d"),
}


def plot_combined(name: str, case: dict, results: dict[str, list[dict]]) -> None:
    """One figure per loading case: reference curve plus every solver's
    stress-strain curve, so all configured mechanical solvers can be
    compared directly against each other and against Schneider & Kästner
    (2025)."""
    i, j = int(case["i"]), int(case["j"])
    eps_key = f"eps_{_AXIS[i]}{_AXIS[j]}"
    sig_key = f"sig_{_AXIS[i]}{_AXIS[j]}"

    ref = np.loadtxt(os.path.join(here, case["ref_csv"]), delimiter=",", skiprows=1)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ref[:, 0], ref[:, 1], "k--", linewidth=1.2, label="Schneider & Kästner (2025)")
    for solver_label, history in results.items():
        style = _SOLVER_STYLE.get(solver_label, {})
        ax.plot([r[eps_key] for r in history], [r[sig_key] for r in history],
                 color=style.get("color"), marker=style.get("marker"),
                 markersize=3, linewidth=1.2, label=solver_label)
    ax.set_xlabel(case["xlabel"])
    ax.set_ylabel(case["ylabel"])
    ax.set_title(case["title"])
    ax.legend()
    ax.grid(True, linewidth=0.5, alpha=0.6)
    fig.tight_layout()
    plot_path = f"{output}/{case['jobname']}_comparison_all_solvers.png"
    save_figure(fig, plot_path, dpi=150)
    plt.close(fig)
    print(f"Written → {plot_path}")


def print_summary(rows: list[dict]) -> None:
    print(f"\n{'loading':<8} {'solver':<13} {'formulation':<19} {'scheme':<9} "
          f"{'steps':>6} {'total time [s]':>15} {'final max(d)':>13} "
          f"{'peak stress [MPa]':>18} {'eps at peak':>12} {'mech fails':>10} {'helm fails':>10}")
    for r in rows:
        print(f"{r['loading']:<8} {r['solver_label']:<13} {r['formulation']:<19} {r['scheme']:<9} "
              f"{r['n_steps']:>6} {r['total_time_s']:>15.1f} {r['final_max_d']:>13.4f} "
              f"{r['peak_stress_MPa']:>18.2f} {r['eps_at_peak_stress']:>12.2e} "
              f"{r['n_mech_fail']:>10} {r['n_helm_fail']:>10}")

    print(f"\nWritten → {write_summary_csv(rows)}")


def write_summary_csv(rows: list[dict]) -> str:
    """{output}/solver_comparison_summary.csv, read by collect_table.py."""
    summary_path = f"{output}/solver_comparison_summary.csv"
    with open(summary_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return summary_path


def main():
    global output, toler_lin, toler_helm, write_fields, write_every
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--loading", choices=["tension", "shear", "both"], default="both",
                         help="which loading case(s) to run (default: both, run sequentially)")
    parser.add_argument("--solvers", default="all",
                         help="comma-separated SOLVER_CONFIGS labels to run, or 'all' (default): "
                              + ", ".join(label for label, _, _ in SOLVER_CONFIGS))
    parser.add_argument("--out", default=output, help=f"output folder (default: {output})")
    parser.add_argument("--toler-lin", type=float, default=toler_lin,
                         help=f"mechanics CG relative tolerance (default: {toler_lin:g})")
    parser.add_argument("--toler-helm", type=float, default=toler_helm,
                         help=f"damage (Helmholtz) CG relative tolerance (default: {toler_helm:g})")
    parser.add_argument("--no-warmup", action="store_true",
                         help="skip the untimed warm-up increment before each solver")
    parser.add_argument("--write-fields", action="store_true",
                         help="also write the fields (.h5/.xdmf); default: only the *_history.csv "
                              "and the summary")
    parser.add_argument("--write-every", type=int, default=1,
                         help="with --write-fields: write every N-th load step and the last one "
                              "(default: 1, all; a large N keeps only the final state)")
    args = parser.parse_args()
    write_fields, write_every = args.write_fields, args.write_every

    output = args.out
    # Persistent compilation cache: the material kernels are fresh jax.jit closures
    # in every run, so without it the timed run would recompile what the warm-up
    # already compiled. Keyed by the compiled program, shared by all runs in --out.
    jax.config.update("jax_compilation_cache_dir", os.path.join(output, ".jax_cache"))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    toler_lin, toler_helm = args.toler_lin, args.toler_helm
    print(f"Tolerances: lin={toler_lin:g} (maxiter_lin {maxiter_lin}), helm={toler_helm:g} "
          f"(maxiter_lin {maxiter_helm}), staggered abs={toler_st_abs:g} rel={toler_st_rel:g} "
          f"(maxiter_lin {maxiter_st})")
    os.makedirs(output, exist_ok=True)
    print(f"Devices  : {describe(n)}")
    loading_names = list(LOADING_CASES) if args.loading == "both" else [args.loading]

    if args.solvers == "all":
        solver_configs = SOLVER_CONFIGS
    else:
        wanted = {s.strip() for s in args.solvers.split(",")}
        solver_configs = [c for c in SOLVER_CONFIGS if c[0] in wanted]
        missing = wanted - {c[0] for c in solver_configs}
        if missing:
            raise SystemExit(f"unknown --solvers label(s) {sorted(missing)}, expected one of "
                              f"{[label for label, _, _ in SOLVER_CONFIGS]}")

    summary_rows = []
    for loading_name in loading_names:
        case = LOADING_CASES[loading_name]
        results: dict[str, list[dict]] = {}
        for solver_label, formulation, scheme in solver_configs:
            warmup_s = 0.0 if args.no_warmup else warm_up(case, formulation, scheme)
            if not args.no_warmup:
                print(f"\nWarm-up  : {loading_name} [{solver_label}] {warmup_s:.1f} s (untimed)")
            t0 = time.perf_counter()
            history = run_case(loading_name, case, solver_label, formulation, scheme)
            total_time_s = time.perf_counter() - t0
            results[solver_label] = history

            i, j = int(case["i"]), int(case["j"])
            sig_key = f"sig_{_AXIS[i]}{_AXIS[j]}"
            eps_key = f"eps_{_AXIS[i]}{_AXIS[j]}"
            peak = max(history, key=lambda h: h[sig_key])
            summary_rows.append({
                "loading": loading_name, "solver_label": solver_label,
                "formulation": formulation, "scheme": scheme,
                "n_steps": len(history), "total_time_s": total_time_s, "warmup_s": warmup_s,
                "final_max_d": history[-1]["max_d"],
                "peak_stress_MPa": peak[sig_key],
                "eps_at_peak_stress": peak[eps_key],
                "n_mech_fail": sum(not h["converged_mech"] for h in history),
                "n_helm_fail": sum(not h["converged_helm"] for h in history),
                "toler_lin": toler_lin, "toler_helm": toler_helm,
                "toler_st_abs": toler_st_abs, "toler_st_rel": toler_st_rel,
            })
            # Rewritten after every solver: a run that dies later keeps the finished rows.
            write_summary_csv(summary_rows)

        plot_combined(loading_name, case, results)

    print_summary(summary_rows)


if __name__ == "__main__":
    main()
