"""
Fracture problem: mechanics plus AT2 phase-field damage, solved by a
staggered loop for one prescribed macroscopic strain (one increment).

Amor split, AT2 degradation and hybrid irreversibility (Schneider & Kaestner
2025). The caller carries (d, H) across increments; solve_fracture_incremental
does so over problems.incremental.
"""

import utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

from typing import Any, NamedTuple, Sequence, Tuple, cast

import jax.numpy as jnp
import numpy as np

from materialmodels.assembly import assemble_pff_local_update
from materialmodels.phasefield.degradation import Gc_field, k_res_field
from materialmodels.phasefield.driving_force import lame_field, strain_energy_amor_split, update_history_hybrid
from operators.green import build_freq_grid
from post.fields import homogenize, macroscopic_response, mechanical_fields
from problems.incremental import IncrementResult, Observer, solve_stepping
from problems.mechanics import build_elastic_solver
from solvers.elliptic.base import EllipticSolver
from solvers.elliptic.scalar import solve_damage_helmholtz_cg
from solvers.elliptic.vector.mixed_bc import _ZERO_CONTROL
from solvers.types import EllipticSolution, SolveStatus
from utils.monitor import Monitor, format_status, get_monitor


class FractureIncrement(NamedTuple):
    """
    One staggered mechanics/phase-field increment.

    Attributes
    ----------
    mechanics : EllipticSolution of the last mechanical solve; its status
                sums the CG iterations of every sweep
    d, H      : (Nv,) damage and history variable
    psi_pos   : (Nv,) tensile driving force (Amor split)
    damage    : SolveStatus of the damage CG, iterations summed over sweeps
    staggered : SolveStatus of the staggered loop (sweeps, err_abs); Python
                values from solve_fracture, JAX arrays from solve_fracture_fixed
    err_rel   : err_abs / max|d_new| of the last sweep
    """

    mechanics: EllipticSolution
    d:         jnp.ndarray
    H:         jnp.ndarray
    psi_pos:   jnp.ndarray
    damage:    SolveStatus
    staggered: SolveStatus
    err_rel:   float | jnp.ndarray

    @property
    def eps(self) -> jnp.ndarray:
        """(3, 3, Nv) degraded strain."""
        return self.mechanics.grad

    @property
    def sigma(self) -> jnp.ndarray:
        """(3, 3, Nv) degraded stress."""
        return self.mechanics.flux

    @property
    def delta(self) -> jnp.ndarray:
        """(3, 3, Nv) last strain correction."""
        return self.mechanics.delta

    @property
    def eps_bar(self) -> jnp.ndarray:
        """(3, 3) macroscopic strain, stress-controlled entries solved."""
        return self.mechanics.grad_bar

    @property
    def converged(self) -> bool | jnp.ndarray:
        """Staggered-loop convergence."""
        return self.staggered.converged

    def statuses(self) -> dict[str, SolveStatus]:
        return {"staggered": self.staggered, "mech": self.mechanics.status, "damage": self.damage}

    def macroscopic(self) -> dict[str, Any]:
        """Homogenized response plus ``damage_mean``/``damage_max``."""
        return macroscopic_response(*homogenize(self.eps, self.sigma), scalars={"damage": self.d})

    def fields(self, n: Tuple[int, ...], L: Tuple[float, ...]) -> dict[str, np.ndarray]:
        """Mechanical fields plus "damage" and "strain_energy_pos"."""
        fields = mechanical_fields(self.eps, self.sigma, self.eps_bar, n, L)
        fields["damage"] = np.asarray(self.d).reshape(n).astype(np.float64)
        fields["strain_energy_pos"] = np.asarray(self.psi_pos).reshape(n).astype(np.float64)
        return fields


def _setup(n, L, phase, materials, formulation, scheme, control, toler_lin, maxiter_cg, k_res):
    """Solver and per-voxel material arrays shared by both fracture entry points."""
    solver = build_elastic_solver(formulation, n, L, materials, scheme, control, toler_lin, maxiter_cg)
    pff_local_update = assemble_pff_local_update(materials, phase)
    lam_vox, mu_vox = lame_field(materials, phase)
    k_res_arr = k_res_field(materials, phase) if k_res is None else k_res
    return solver, pff_local_update, lam_vox, mu_vox, build_freq_grid(n, L), k_res_arr


def solve_fracture(
    n:            Tuple[int, ...],
    L:            Tuple[float, ...],
    phase:        jnp.ndarray,
    materials:    list,
    eps_bar:      jnp.ndarray,
    l0:           float,
    Gc:           float | jnp.ndarray | None,
    d_init:       jnp.ndarray,
    H_init:       jnp.ndarray,
    formulation:  str = "lippmann_schwinger",
    scheme:       str = "rotated",
    control:      Tuple[Tuple[int, ...], ...] | None = None,
    stress_goal:  jnp.ndarray | None = None,
    toler_lin:    float = 1e-6,
    maxiter_cg:   int = 1000,
    toler_helm:   float = 1e-4,
    maxiter_helm: int = 300,
    eta:          float = 0.0,
    dt:           float = 1.0,
    d_thres:      float = 0.95,
    k_res:        float | jnp.ndarray | None = None,
    toler_st_abs: float = 1e-2,
    toler_st_rel: float = 1e-3,
    maxiter_st:   int = 200,
) -> FractureIncrement:
    """
    One staggered mechanics/phase-field increment.

    Per iteration: degraded tangent at the previous strain, mechanical solve,
    driving force psi+ (Amor), history update (hybrid), damage solve, then
    stop when max|d_new - d_old| < toler_st_abs (or relative).

    Parameters
    ----------
    n, L        : grid shape and domain size
    phase       : (Nv,) int phase index
    materials   : material per phase
    eps_bar     : (3, 3) macroscopic strain; stress-controlled entries ignored
    l0          : phase-field length scale
    Gc          : None gathers each material's Gc; a scalar or (Nv,) overrides.
                  A uniform Gc is passed on as a scalar (exact-Laplacian solve)
    d_init, H_init : (Nv,) damage and history from the previous increment
    formulation : "lippmann_schwinger", "displacement" or "fourier_galerkin"
                  (see solve_mechanics)
    scheme      : "standard" or "rotated"
    control     : (3, 3) 0/1 mask, 1 = stress-controlled (None = pure strain)
    stress_goal : (3, 3) target stress, stress-controlled entries only
    toler_lin, maxiter_cg    : mechanical CG tolerance and cap
    toler_helm, maxiter_helm : damage CG tolerance and cap
    eta, dt     : viscous regularization of the damage equation
    d_thres     : hybrid irreversibility threshold
    k_res       : residual stiffness; None gathers each material's k_res
    toler_st_abs, toler_st_rel, maxiter_st : staggered convergence

    Returns
    -------
    FractureIncrement
    """
    control = control if control is not None else _ZERO_CONTROL
    stress_goal_arr = jnp.zeros((3, 3)) if stress_goal is None else stress_goal
    solver, pff_local_update, lam_vox, mu_vox, xi_flat, k_res_arr = _setup(
        n, L, phase, materials, formulation, scheme, control, toler_lin, maxiter_cg, k_res)

    if Gc is None:
        Gc = Gc_field(materials, phase)
    # A uniform per-voxel Gc becomes a scalar: the cheaper exact-Laplacian solve.
    if jnp.ndim(Gc) > 0:
        Gc_min, Gc_max = float(jnp.min(Gc)), float(jnp.max(Gc))
        if Gc_min == Gc_max:
            Gc = Gc_min

    return _staggered_loop(
        n=n, l0=l0, solver=solver, stress_goal_arr=stress_goal_arr,
        pff_local_update=pff_local_update, lam_vox=lam_vox, mu_vox=mu_vox, xi_flat=xi_flat,
        k_res_arr=k_res_arr, Gc=Gc, eps_bar=eps_bar, d_init=d_init, H_init=H_init,
        toler_helm=toler_helm, maxiter_helm=maxiter_helm, eta=eta, dt=dt, d_thres=d_thres,
        toler_st_abs=toler_st_abs, toler_st_rel=toler_st_rel, maxiter_st=maxiter_st,
        early_exit=True,
    )


def _staggered_loop(
    n, l0, solver: EllipticSolver, stress_goal_arr,
    pff_local_update, lam_vox, mu_vox, xi_flat, k_res_arr, Gc,
    eps_bar, d_init, H_init,
    toler_helm, maxiter_helm, eta, dt, d_thres,
    toler_st_abs, toler_st_rel, maxiter_st, early_exit: bool,
) -> FractureIncrement:
    """
    Staggered loop shared by solve_fracture (``early_exit=True``: Python break,
    float results) and solve_fracture_fixed (always ``maxiter_st`` iterations,
    array results, vmap/jit-safe).

    The tangent is frozen at the previous iteration's strain: the Amor split
    makes stress nonlinear in eps even at fixed d, and freezing it keeps the
    linear CG solvers usable. It converges to the consistent solution because
    eps_prev equals eps at staggered convergence.
    """
    d_st = d_init
    H_st = H_init
    Nv = lam_vox.shape[0]
    eps_prev = jnp.ones((3, 3, Nv)) * eps_bar[:, :, None]

    # One monitored stage per staggered sweep (shown at log level "sweep").
    # Eager path only: with early_exit=False this loop may be running under a
    # jit/vmap trace, where a wall clock and float() of the error mean nothing.
    mon = get_monitor() if early_exit else Monitor(level=None)
    mech_iterations = damage_iterations = 0
    for iter_st in range(1, maxiter_st + 1):
        with mon.stage("sweep", iter_st) as sw:
            d_prev_st = d_st

            _, C_eff = pff_local_update(eps_prev, d_st)

            mech = solver.solve(C_eff, eps_bar, stress_goal_arr)
            mech_iterations = mech_iterations + mech.status.iterations
            eps = mech.grad
            eps_prev = eps

            psi_pos, _ = strain_energy_amor_split(eps, lam_vox, mu_vox)
            H_st = update_history_hybrid(H_st, psi_pos, d_prev_st, d_thres=d_thres)

            d_st, damage = solve_damage_helmholtz_cg(
                H_st, xi_flat, n, l0, Gc, d_prev_st,
                toler_cg=toler_helm, maxiter=maxiter_helm, eta=eta, dt=dt, k=k_res_arr,
            )
            damage_iterations = damage_iterations + damage.iterations

            diff = jnp.max(jnp.abs(d_st - d_prev_st))
            if early_exit:
                # concrete Python float/bool -- fine outside vmap/jit (eager),
                # which is the only context solve_fracture is ever called in.
                err_abs = float(diff)
                err_rel = float(diff / (jnp.max(jnp.abs(d_st)) + 1e-30))
                staggered_converged = err_abs < toler_st_abs or err_rel < toler_st_rel
                if mon.enabled("sweep"):
                    sw.note(f"err_abs={err_abs:.3e}  d_max={float(jnp.max(d_st)):.4f}  "
                            f"{format_status('mech', mech.status)}  {format_status('damage', damage)}")
                if staggered_converged:
                    break
            else:
                # stay array-valued -- float()/bool() on a batched/traced value
                # would raise under vmap; every batch lane must run the same
                # (here: all maxiter_st) iterations regardless of its own
                # convergence, so there's nothing to break out of anyway.
                err_abs = diff
                err_rel = diff / (jnp.max(jnp.abs(d_st)) + 1e-30)
                staggered_converged = jnp.logical_or(err_abs < toler_st_abs, err_rel < toler_st_rel)

    return FractureIncrement(
        mechanics=mech._replace(status=mech.status._replace(iterations=mech_iterations)),
        d=d_st, H=H_st, psi_pos=psi_pos,
        damage=damage._replace(iterations=damage_iterations),
        staggered=SolveStatus(staggered_converged, iter_st, err_abs),
        err_rel=err_rel,
    )


def solve_fracture_fixed(
    n:            Tuple[int, ...],
    L:            Tuple[float, ...],
    phase:        jnp.ndarray,
    materials:    list,
    eps_bar:      jnp.ndarray,
    l0:           float,
    Gc:           float | jnp.ndarray | None,
    d_init:       jnp.ndarray,
    H_init:       jnp.ndarray,
    formulation:  str = "lippmann_schwinger",
    scheme:       str = "rotated",
    control:      Tuple[Tuple[int, ...], ...] | None = None,
    stress_goal:  jnp.ndarray | None = None,
    toler_lin:    float = 1e-6,
    maxiter_cg:   int = 1000,
    toler_helm:   float = 1e-4,
    maxiter_helm: int = 300,
    eta:          float = 0.0,
    dt:           float = 1.0,
    d_thres:      float = 0.95,
    k_res:        float | jnp.ndarray | None = None,
    toler_st_abs: float = 1e-2,
    toler_st_rel: float = 1e-3,
    maxiter_st:   int = 200,
) -> FractureIncrement:
    """
    vmap/jit-safe solve_fracture: always ``maxiter_st`` staggered iterations,
    no early exit and no convergence check. Inspect ``.staggered.converged`` per
    batch lane yourself. Parameters as solve_fracture.
    """
    control = control if control is not None else _ZERO_CONTROL
    stress_goal_arr = jnp.zeros((3, 3)) if stress_goal is None else stress_goal
    solver, pff_local_update, lam_vox, mu_vox, xi_flat, k_res_arr = _setup(
        n, L, phase, materials, formulation, scheme, control, toler_lin, maxiter_cg, k_res)

    # Uniformity comes from the materials, not the phase-derived array (a
    # float() on that breaks under vmap). An explicit array Gc is used as given.
    if Gc is None:
        Gc = Gc_field(materials, phase)
        Gc_values = {float(m.Gc) for m in materials if m.Gc is not None}
        if len(Gc_values) == 1:
            Gc = Gc_values.pop()

    return _staggered_loop(
        n=n, l0=l0, solver=solver, stress_goal_arr=stress_goal_arr,
        pff_local_update=pff_local_update, lam_vox=lam_vox, mu_vox=mu_vox, xi_flat=xi_flat,
        k_res_arr=k_res_arr, Gc=Gc, eps_bar=eps_bar, d_init=d_init, H_init=H_init,
        toler_helm=toler_helm, maxiter_helm=maxiter_helm, eta=eta, dt=dt, d_thres=d_thres,
        toler_st_abs=toler_st_abs, toler_st_rel=toler_st_rel, maxiter_st=maxiter_st,
        early_exit=False,
    )


def solve_fracture_incremental_fixed(
    n:            Tuple[int, ...],
    L:            Tuple[float, ...],
    phase:        jnp.ndarray,
    materials:    list,
    eps_bar:      jnp.ndarray,
    l0:           float,
    Gc:           float | jnp.ndarray | None,
    d_init:       jnp.ndarray,
    H_init:       jnp.ndarray,
    dt_step:      float,
    formulation:  str = "lippmann_schwinger",
    scheme:       str = "rotated",
    control:      Tuple[Tuple[int, ...], ...] | None = None,
    stress_goal:  jnp.ndarray | None = None,
    toler_lin:    float = 1e-6,
    maxiter_cg:   int = 1000,
    toler_helm:   float = 1e-4,
    maxiter_helm: int = 300,
    eta:          float = 0.0,
    d_thres:      float = 0.95,
    k_res:        float | jnp.ndarray | None = None,
    toler_st_abs: float = 1e-2,
    toler_st_rel: float = 1e-3,
    maxiter_st:   int = 200,
) -> list[FractureIncrement]:
    """
    vmap/jit-safe solve_fracture_incremental(stepping="fixed"), built on
    solve_fracture_fixed: a static number of steps, no cutbacks, never raises.
    Use it to vmap over RVE realizations (batch ``phase``).

    Returns
    -------
    list[FractureIncrement], one per step (no IncrementResult bookkeeping);
    check ``.staggered.converged`` per lane yourself
    """
    if not (0.0 < dt_step <= 1.0):
        raise ValueError(f"dt_step must be in (0, 1], got {dt_step}")
    n_steps = max(1, round(1.0 / dt_step))
    dt_actual = 1.0 / n_steps

    d, H = d_init, H_init
    results = []
    for step in range(1, n_steps + 1):
        t = step * dt_actual
        sol = solve_fracture_fixed(
            n, L, phase, materials, t * eps_bar, l0, Gc, d, H,
            formulation=formulation, scheme=scheme, control=control, stress_goal=stress_goal,
            toler_lin=toler_lin, maxiter_cg=maxiter_cg,
            toler_helm=toler_helm, maxiter_helm=maxiter_helm,
            eta=eta, dt=dt_actual, d_thres=d_thres, k_res=k_res,
            toler_st_abs=toler_st_abs, toler_st_rel=toler_st_rel, maxiter_st=maxiter_st,
        )
        d, H = sol.d, sol.H
        results.append(sol)
    return results


def solve_fracture_incremental(
    n:            Tuple[int, ...],
    L:            Tuple[float, ...],
    phase:        jnp.ndarray,
    materials:    list,
    eps_bar:      jnp.ndarray,
    l0:           float,
    Gc:           float | jnp.ndarray | None,
    d_init:       jnp.ndarray,
    H_init:       jnp.ndarray,
    stepping:     str = "single",
    formulation:  str = "lippmann_schwinger",
    scheme:       str = "rotated",
    control:      Tuple[Tuple[int, ...], ...] | None = None,
    stress_goal:  jnp.ndarray | None = None,
    toler_lin:    float = 1e-6,
    maxiter_cg:   int = 1000,
    toler_helm:   float = 1e-4,
    maxiter_helm: int = 300,
    eta:          float = 0.0,
    d_thres:      float = 0.95,
    k_res:        float | jnp.ndarray | None = None,
    toler_st_abs: float = 1e-2,
    toler_st_rel: float = 1e-3,
    maxiter_st:   int = 200,
    dt_step:      float | None = None,
    dt_init:      float = 0.1,
    dt_min:       float = 1e-4,
    dt_max:       float = 0.5,
    factor_inc:   float = 1.5,
    factor_dec:   float = 0.5,
    max_cutbacks: int = 5,
    max_steps:    int = 1000,
    observers:    Sequence[Observer] = (),
) -> list[IncrementResult]:
    """
    solve_fracture, load-stepped via problems.incremental (as solve_mechanics).

    (d, H) and t_prev advance in an internal observer that runs before
    ``observers``, once per accepted increment: cutback attempts must all
    start from the last accepted state. The damage viscosity step is the
    actual increment ``t - t_prev``, not ``dt_step`` (the last fixed step and
    every automatic step differ from it).

    Parameters as solve_fracture plus the load-stepping arguments and
    ``observers`` of solve_mechanics; ``dt_step`` is the load increment
    (``dt`` here means the viscosity step).

    Returns
    -------
    list[IncrementResult]; ``.solution`` is a FractureIncrement
    """
    _state = {"d": d_init, "H": H_init, "t_prev": 0.0}

    def solve_fn(t: float) -> FractureIncrement:
        dt_actual = t - _state["t_prev"]
        return solve_fracture(
            n, L, phase, materials, t * eps_bar, l0, Gc,
            d_init=_state["d"], H_init=_state["H"],
            formulation=formulation, scheme=scheme, control=control, stress_goal=stress_goal,
            toler_lin=toler_lin, maxiter_cg=maxiter_cg,
            toler_helm=toler_helm, maxiter_helm=maxiter_helm,
            eta=eta, dt=dt_actual, d_thres=d_thres, k_res=k_res,
            toler_st_abs=toler_st_abs, toler_st_rel=toler_st_rel, maxiter_st=maxiter_st,
        )

    def advance(result: IncrementResult) -> None:
        sol = cast(FractureIncrement, result.solution)
        _state["d"] = sol.d
        _state["H"] = sol.H
        _state["t_prev"] = result.t

    return solve_stepping(
        solve_fn, stepping, [advance, *observers], dt=dt_step,
        dt_init=dt_init, dt_min=dt_min, dt_max=dt_max, factor_inc=factor_inc,
        factor_dec=factor_dec, max_cutbacks=max_cutbacks, max_steps=max_steps,
    )
