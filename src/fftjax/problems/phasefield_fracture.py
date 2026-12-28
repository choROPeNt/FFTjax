"""
Fracture problem: mechanics plus AT2 phase-field damage, solved by a
staggered loop for one prescribed macroscopic strain (one increment).

Amor split, AT2 degradation and hybrid irreversibility (Schneider & Kaestner
2025); a stateful phase-field material (PhaseFieldDruckerPrager) switches the
mechanical sub-solve to the Newton driver. An eigenstrain eps* (e.g. cure
residual stresses) enters as sigma = sigma(eps - eps*, d). The caller carries (d, H) and the
plastic state across increments; solve_phasefield_fracture_incremental does so over
problems.utils.incremental.
"""

# The staggered loop runs at least one sweep (maxiter_st >= 1 is checked), which
# binds everything read after it; the checker cannot see through the loop.
# pyright: reportPossiblyUnboundVariable=false

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

from typing import Any, Callable, NamedTuple, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from fftjax.materialmodels.assembly import (assemble_C_field,
                                     assemble_inelastic_pff_local_update,
                                     assemble_pff_driving_force,
                                     assemble_pff_local_update)
from fftjax.materialmodels.base import has_history, is_damageable
from fftjax.materialmodels.phasefield.degradation import Gc_field, k_res_field
from fftjax.materialmodels.phasefield.driving_force import update_history_hybrid
from fftjax.materialmodels.stiffness import as_stiffness
from fftjax.operators.galerkin import build_galerkin_projector
from fftjax.operators.green import build_freq_grid, build_reference_green_operator
from fftjax.post.fields import field_to_grid, homogenize, macroscopic_response, mechanical_fields, to_voigt
from fftjax.problems.utils.incremental import IncrementResult, Observer, solve_stepping
from fftjax.problems.elastic import elastic_solver_from_op
from fftjax.solvers.elliptic.vector.displacement_based_nonlinear import build_newton_kernels, solve_displacement_based_nonlinear
from fftjax.solvers.fixed_point.anderson import Accelerator, build_accelerator
from fftjax.solvers.elliptic.scalar import solve_damage_helmholtz_bounded, solve_damage_helmholtz_cg
from fftjax.solvers.elliptic.vector.displacement_based import DisplacementBasedSolver
from fftjax.solvers.elliptic.vector.lippmann_schwinger import LippmannSchwingerSolver
from fftjax.solvers.elliptic.vector.mixed_bc import _ZERO_CONTROL
from fftjax.solvers.types import EllipticSolution, SolveStatus
from fftjax.utils.monitor import Monitor, format_status, get_monitor

# Sweeps with converged damage but failed Newton before giving up (see use).
_NR_STALL_SWEEPS = 10   # Newton converged ~1 sweep in 4 at its floor on the bi cell;
                        # at 5, P(premature give-up) ~ 0.75^5 = 24%, at 10 ~ 6%
# Sweeps with a DIVERGED Newton (residual above _NR_DIVERGED_RES) before
# giving up, whatever the damage does (see use).
_NR_DIVERGED_SWEEPS = 3
_NR_DIVERGED_RES    = 1.0


class PhaseFieldFractureIncrement(NamedTuple):
    """
    One staggered mechanics/phase-field increment.

    Attributes
    ----------
    mechanics : EllipticSolution of the last mechanical solve; its status is
                the CG's (linear path) or Newton's (plastic path), iterations
                summed over the sweeps. On the Newton path ``delta`` is the
                zero-mean fluctuation eps - mean(eps)
    d, H      : (Nv,) damage and history variable
    psi_pos   : (Nv,) tensile driving force
    damage    : SolveStatus of the damage solve, iterations summed over sweeps
    staggered : SolveStatus of the staggered loop (sweeps, err_abs); Python
                values from solve_phasefield_fracture, JAX arrays from solve_phasefield_fracture_fixed
    err_rel   : err_abs / max|d_new| of the last sweep
    eps_p, alpha, W_p : plastic strain (3, 3, Nv), accumulated plastic strain
                and plastic work (Nv,) -- Newton path only, None otherwise
    """

    mechanics: EllipticSolution
    d:         jnp.ndarray
    H:         jnp.ndarray
    psi_pos:   jnp.ndarray
    damage:    SolveStatus
    staggered: SolveStatus
    err_rel:   float | jnp.ndarray
    eps_p:     jnp.ndarray | None = None
    alpha:     jnp.ndarray | None = None
    W_p:       jnp.ndarray | None = None

    @property
    def eps(self) -> jnp.ndarray:
        """(3, 3, Nv) total strain (eigenstrain included)."""
        return self.mechanics.grad

    @property
    def sigma(self) -> jnp.ndarray:
        """(3, 3, Nv) degraded stress."""
        return self.mechanics.flux

    @property
    def delta(self) -> jnp.ndarray:
        return self.mechanics.delta

    @property
    def eps_bar(self) -> jnp.ndarray:
        """(3, 3) macroscopic strain, stress-controlled entries solved."""
        return self.mechanics.grad_bar

    @property
    def converged(self) -> bool | jnp.ndarray:
        """Staggered-loop convergence."""
        return self.staggered.converged

    @property
    def plastic(self) -> bool:
        return self.eps_p is not None

    def statuses(self) -> dict[str, SolveStatus]:
        mech = "newton" if self.plastic else "mech"
        return {"staggered": self.staggered, mech: self.mechanics.status, "damage": self.damage}

    def macroscopic(self) -> dict[str, Any]:
        """Homogenized response plus damage (and plastic strain) mean/max."""
        scalars = {"damage": self.d}
        if self.alpha is not None:
            scalars["plastic_strain"] = self.alpha
        return macroscopic_response(*homogenize(self.eps, self.sigma), scalars=scalars)

    def fields(self, n: Tuple[int, ...], L: Tuple[float, ...]) -> dict[str, np.ndarray]:
        """Mechanical fields, "damage", "strain_energy_pos", and "strain_p"
        (alpha) / "plastic_work" on the Newton path."""
        fields = mechanical_fields(self.eps, self.sigma, self.eps_bar, n, L)
        fields["damage"] = np.asarray(self.d).reshape(n).astype(np.float64)
        fields["strain_energy_pos"] = np.asarray(self.psi_pos).reshape(n).astype(np.float64)
        if self.plastic:
            fields["strain_p"] = np.asarray(self.alpha).reshape(n).astype(np.float64)
            fields["plastic_work"] = np.asarray(self.W_p).reshape(n).astype(np.float64)
        return fields

    def optional_fields(self, n: Tuple[int, ...]) -> dict[str, np.ndarray]:
        """What a restart needs beyond ``fields`` (utils.io.reader.
        read_phasefield_fracture_checkpoint): "history" (H) and "eps_p" (Voigt)."""
        fields = {"history": np.asarray(self.H).reshape(n).astype(np.float64)}
        if self.eps_p is not None:
            fields["eps_p"] = to_voigt(field_to_grid(self.eps_p, n)).astype(np.float64)
        return fields


def _has_plastic_pff(materials) -> bool:
    """
    Whether a material is a stateful phase-field material (plastic and
    damageable), as the assembly layer decides it; static.
    """
    return any((is_damageable(m) and has_history(m)) for m in materials)


def _require_newton_compatible(formulation: str, materials) -> None:
    """Raise for the combinations the nonlinear mechanical path cannot do."""
    if formulation != "displacement":
        names = [str(m) for m in materials if (is_damageable(m) and has_history(m))]
        raise ValueError(
            f"formulation={formulation!r} cannot be used with a stateful "
            f"phase-field material ({names[0]}) -- its mechanical sub-solve is "
            "a Newton iteration on the true heterogeneous tangent, which only "
            "the displacement-based formulation provides; the "
            "lippmann_schwinger reference-medium form has no nonlinear path. "
            "Use formulation='displacement'"
        )


class PhaseFieldFractureSetup(NamedTuple):
    """What solve_phasefield_fracture derives from the problem definition alone, shared across increments; see ``prepare_phasefield_fracture``."""
    key:              tuple            # what it was built for, checked by solve_phasefield_fracture
    mechanics:        str              # "newton" | "linear"
    nl_local_update:  Callable | None  # newton: (eps, state, d) -> (sigma, C_tan, new_state)
    nl_driving_force: Callable | None  # newton: jitted (eps, state) -> (drive, psi_pos)
    state0:           tuple | None     # newton: virgin plastic state
    C0:               jnp.ndarray | None  # newton: fixed elastic reference of the CG preconditioner
    newton_kernels:   object | None    # newton: solvers.elliptic.vector.displacement_based_nonlinear.NewtonKernels
    pff_local_update: Callable | None  # linear: (eps, d) -> (sigma, C_tan)
    pff_driving_force: Callable | None  # linear: jitted eps -> psi_pos, each phase by its split
    xi_flat:          jnp.ndarray
    k_res_arr:        jnp.ndarray | float
    Gc:               jnp.ndarray | float
    Gc_heterogeneous: bool
    elastic_op:       object | None    # reference Green operator / Galerkin projector


def _setup_key(n, formulation, control, maxiter_lin, linear_solver, n_devices):
    return (tuple(int(v) for v in n), formulation,
            tuple(tuple(int(c) for c in row) for row in control),
            int(maxiter_lin), linear_solver, n_devices)


def prepare_phasefield_fracture(
    n:             Tuple[int, ...],
    L:             Tuple[float, ...],
    phase:         jnp.ndarray,
    materials:     list,
    Gc:            float | jnp.ndarray | None = None,
    k_res:         float | jnp.ndarray | None = None,
    formulation:   str = "lippmann_schwinger",
    scheme:        str = "rotated",
    control:       Tuple[Tuple[int, ...], ...] | None = None,
    maxiter_lin:   int = 1000,
    linear_solver: str = "cg",
    n_devices:     int | None = None,
) -> PhaseFieldFractureSetup:
    """
    Build once what every increment shares: material callables, frequency
    grid, Gc / k_res / Lame fields, the reference operator and, for a stateful
    phase-field material, the compiled Newton kernels and jitted driving force.
    Pass it as solve_phasefield_fracture's ``setup`` (solve_phasefield_fracture_incremental does).

    On the Newton path this is what avoids recompiling the mechanical solve
    every sweep (3.5-22 s per sweep at 24^3, 44-83% of its time; FINDINGS.md
    F20): the callable takes the damage field as an argument. Parameters are
    solve_phasefield_fracture's; those that shape compiled code are checked.
    """
    if formulation not in ("lippmann_schwinger", "displacement", "fourier_galerkin"):
        raise ValueError(
            f"unknown formulation {formulation!r}, expected 'lippmann_schwinger', "
            f"'displacement', or 'fourier_galerkin'"
        )
    control = control if control is not None else _ZERO_CONTROL

    # A stateful phase-field material needs the Newton sub-solve; decided from
    # the (static) materials.
    mechanics = "newton" if _has_plastic_pff(materials) else "linear"
    if mechanics == "newton":
        _require_newton_compatible(formulation, materials)
        update, drive, state0 = assemble_inelastic_pff_local_update(materials, phase)

        def _nl_update(eps_field, state, d_field):
            # d is an ARGUMENT, never captured: one compilation for every sweep.
            return update(eps_field, d_field, state)

        nl_local_update = _nl_update

        nl_driving_force = jax.jit(drive)
        # Fixed elastic reference for the CG preconditioner -- see
        # _staggered_loop's docstring for why not the default.
        C0 = assemble_C_field(materials, phase).mean()
        newton_kernels = build_newton_kernels(
            n, nl_local_update, control=control, maxiter_lin=maxiter_lin,
            n_devices=n_devices, linear_solver=linear_solver)
        pff_local_update = pff_driving_force = None
    else:
        nl_local_update = nl_driving_force = state0 = C0 = newton_kernels = None
        pff_local_update = assemble_pff_local_update(materials, phase)
        pff_driving_force = assemble_pff_driving_force(materials, phase)

    xi_flat = build_freq_grid(n, L)
    k_res_arr = k_res_field(materials, phase) if k_res is None else k_res

    if Gc is None:
        Gc = Gc_field(materials, phase)
    # A uniform per-voxel Gc collapses to the scalar (exact-Laplacian) solve.
    Gc_heterogeneous = isinstance(Gc, jnp.ndarray) and jnp.ndim(Gc) > 0
    if Gc_heterogeneous:
        Gc_min, Gc_max = float(jnp.min(Gc)), float(jnp.max(Gc))
        if Gc_min == Gc_max:
            Gc = Gc_min
            Gc_heterogeneous = False

    if formulation == "lippmann_schwinger":
        elastic_op = build_reference_green_operator(n, L, materials, scheme=scheme)
    elif formulation == "fourier_galerkin":
        elastic_op = build_galerkin_projector(n, L, scheme=scheme)
    else:
        elastic_op = None

    return PhaseFieldFractureSetup(
        key=_setup_key(n, formulation, control, maxiter_lin, linear_solver, n_devices),
        mechanics=mechanics, nl_local_update=nl_local_update,
        nl_driving_force=nl_driving_force, state0=state0, C0=C0,
        newton_kernels=newton_kernels, pff_local_update=pff_local_update,
        pff_driving_force=pff_driving_force, xi_flat=xi_flat, k_res_arr=k_res_arr,
        Gc=Gc, Gc_heterogeneous=Gc_heterogeneous, elastic_op=elastic_op,
    )


def solve_phasefield_fracture(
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
    maxiter_lin:   int = 1000,
    toler_helm:   float = 1e-4,
    maxiter_helm: int = 300,
    eta:          float = 0.0,
    dt:           float = 1.0,
    d_thres:      float = 0.95,
    k_res:        float | jnp.ndarray | None = None,
    toler_st_abs: float = 1e-2,
    toler_st_rel: float = 1e-3,
    maxiter_st:   int = 200,
    state_init:   object | None = None,
    toler_nr:     float = 1e-8,
    maxiter_nr:   int = 50,
    accelerator:  Accelerator | None = None,
    d_cap:        float = 1.0,
    eps_init:     jnp.ndarray | None = None,
    line_search:  int = 0,
    linear_solver: str = "cg",
    damage_bounds: str = "clip",
    irreversibility: str = "sweep",
    setup:        PhaseFieldFractureSetup | None = None,
    eps_star:     jnp.ndarray | None = None,
    toler_outer:  float | None = None,
    rise_abort:   int = 0,
    warm_start:   bool = False,
    accel_outer:  bool = False,
    u_init:       jnp.ndarray | None = None,
    n_devices:    int | None = None,
    toler_helm_abs: float = 0.0,
) -> PhaseFieldFractureIncrement:
    """
    One staggered mechanics/phase-field increment. Per sweep: degraded tangent
    at the previous sweep's strain, mechanical solve (EllipticSolver, or Newton
    for a stateful material), driving force psi+ (Amor), hybrid history
    (Steinke & Kaliske 2019), damage solve; stop when max|d_new - d_old| <
    toler_st_abs (or relative).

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
                  (see solve_elastic); the Newton path needs "displacement"
    scheme      : "standard" or "rotated"
    control     : (3, 3) 0/1 mask, 1 = stress-controlled (None = pure strain)
    stress_goal : (3, 3) target stress, stress-controlled entries only
    toler_lin, maxiter_lin    : mechanical CG tolerance and cap
    toler_outer : lippmann_schwinger mixed-BC outer tolerance, relative to the
                  mean stress (None = the solver's 1e-6). Once a crack spans the
                  cell the mean stress is near zero and 1e-6 sits below what a
                  CG at toler_lin delivers: up to maxiter_outer CG solves a sweep
    toler_helm, maxiter_helm : damage CG tolerance and cap
    toler_helm_abs : RMS damage error at which the damage CG also stops (0 = off);
                  solve_damage_helmholtz_cg ``toler_abs``. Not with damage_bounds="solve"
    eta, dt     : viscous term (eta/dt)(d - d_init). What lets a cutback
                  stabilize a softening increment (the staggered gain falls
                  with eta/dt); with eta ~ 0 an unstable increment diverges at
                  any dt. A modelling choice: damage lags ~eta/(Gc/l0) in dt,
                  and dt is the LOAD FRACTION, so eta must be rescaled with
                  eps_bar (FINDINGS.md, Pinned settings)
    d_thres     : hybrid irreversibility threshold
    k_res       : residual stiffness; None gathers each material's k_res
    toler_st_abs, toler_st_rel, maxiter_st : staggered convergence
    rise_abort  : give up on the increment (the stepper cuts back) once the
                  staggered error has risen in this many consecutive sweeps and
                  is above twice its minimum; 0 = off, only maxiter_st ends it
    warm_start  : linear path, lippmann_schwinger or displacement: each mechanical
                  CG starts from the previous sweep's (first: increment's)
                  fluctuation and resolved free strains instead of zero. Same
                  stopping test; results change within toler_lin (off: bit for
                  bit as before)
    n_devices   : device cap for domain decomposition (None = all); the bounded
                  damage solve (damage_bounds="solve") stays on one device
    u_init      : (3, Nv) displacement fluctuation the first sweep's warm start
                  uses (displacement formulation; the last increment's
                  ``mechanics.potential``)
    accel_outer : lippmann_schwinger with stress-controlled components: Anderson
                  on the outer loop that drives their mean stress to the goal
    d_cap       : damage ceiling (1.0 = AT2). Below 1 a conditioning
                  regularization that changes the model: a crack keeps
                  g(d_cap) = (1 - d_cap)^2 + k_res stiffness (6.3e-4 at 0.975),
                  keeping the Newton tangent non-degenerate, at the cost of a
                  small spurious stress and under-counted dissipation. Quote it
                  with any result
    accelerator : solvers.fixed_point.anderson accelerator, or None (Picard)
    eps_init    : (3, 3, Nv) strain the first sweep starts from, normally the
                  previous increment's; None = uniform eps_bar. On the Newton
                  path not optional in practice: on the 40^3 two-fiber cell
                  (t 0.41 -> 0.45) the uniform guess drops the lateral
                  contraction, flips the matrix into compression and Newton
                  cycles (29 sweeps, 1213 s, not converged); warm, 5 sweeps,
                  51 s
    linear_solver : Newton path: "cg", "cg_best", "gmres" or "bicgstab" for each correction
    damage_bounds : "clip" (default; solve unconstrained and clip, not the
                  minimizer once a bound is active) or "solve"
                  (solve_damage_helmholtz_bounded); sim/sim/14_root_cause I2
    irreversibility : "sweep" (default; floor and history refer to the previous
                  sweep: d >= D(d), overshoot permanent) or "increment" (to
                  d_init: the accepted state is d = D(d) and the accelerated
                  iterate may step back; meant with damage_bounds="solve"); I3
    line_search : Newton path: max step halvings (0 = full steps). In a cracked
                  RVE CG stops at its cap with relres 0.1-1 and full steps
                  zigzag (60^3 bi cell, sim/sim/12_mini_eta: missed 1e-6 in 30
                  iterations every sweep); 4 halvings converged
    state_init  : plastic state (eps_p, alpha, W_p) of the previous increment
    toler_nr, maxiter_nr : Newton tolerance and cap
    setup       : PhaseFieldFractureSetup from prepare_phasefield_fracture for this problem
    eps_star    : (3, 3, Nv) eigenstrain: stress and driving force from eps - eps*
                  (None = 0); linear path and lippmann_schwinger only

    Returns
    -------
    PhaseFieldFractureIncrement
    """
    if formulation not in ("lippmann_schwinger", "displacement", "fourier_galerkin"):
        raise ValueError(
            f"unknown formulation {formulation!r}, expected 'lippmann_schwinger', "
            f"'displacement', or 'fourier_galerkin'"
        )
    if damage_bounds not in ("clip", "solve"):
        raise ValueError(f"damage_bounds must be 'clip' or 'solve', got {damage_bounds!r}")
    if irreversibility not in ("sweep", "increment"):
        raise ValueError(f"irreversibility must be 'sweep' or 'increment', got {irreversibility!r}")

    control = control if control is not None else _ZERO_CONTROL
    stress_goal_arr = jnp.zeros((3, 3)) if stress_goal is None else stress_goal

    # Per-run preparation: shared when the caller passes it, built here otherwise.
    if setup is None:
        setup = prepare_phasefield_fracture(
            n, L, phase, materials, Gc=Gc, k_res=k_res, formulation=formulation,
            scheme=scheme, control=control, maxiter_lin=maxiter_lin,
            linear_solver=linear_solver, n_devices=n_devices)
    elif setup.key != _setup_key(n, formulation, control, maxiter_lin, linear_solver, n_devices):
        raise ValueError(
            "setup was prepared for a different problem than this call: "
            f"(n, formulation, control, maxiter_lin, linear_solver, n_devices) = {setup.key}, "
            f"called with {_setup_key(n, formulation, control, maxiter_lin, linear_solver, n_devices)}")
    if setup.mechanics == "newton" and state_init is None:
        state_init = setup.state0

    return _staggered_loop(
        n=n, l0=l0, formulation=formulation, control=control, stress_goal_arr=stress_goal_arr,
        pff_local_update=setup.pff_local_update, pff_driving_force=setup.pff_driving_force,
        xi_flat=setup.xi_flat, k_res_arr=setup.k_res_arr,
        Gc=setup.Gc, elastic_op=setup.elastic_op,
        eps_bar=eps_bar, d_init=d_init, H_init=H_init,
        toler_lin=toler_lin, maxiter_lin=maxiter_lin,
        toler_helm=toler_helm, maxiter_helm=maxiter_helm, toler_helm_abs=toler_helm_abs,
        eta=eta, dt=dt, d_thres=d_thres,
        toler_st_abs=toler_st_abs, toler_st_rel=toler_st_rel, maxiter_st=maxiter_st,
        early_exit=True,
        mechanics=setup.mechanics, nl_local_update=setup.nl_local_update,
        nl_driving_force=setup.nl_driving_force, state_init=state_init,
        toler_nr=toler_nr, maxiter_nr=maxiter_nr, C0=setup.C0,
        newton_kernels=setup.newton_kernels,
        accelerator=accelerator, d_cap=d_cap, eps_init=eps_init,
        line_search=line_search, linear_solver=linear_solver,
        damage_bounds=damage_bounds, irreversibility=irreversibility, eps_star=eps_star,
        toler_outer=toler_outer, rise_abort=rise_abort, warm_start=warm_start,
        accel_outer=accel_outer, u_init=u_init, n_devices=n_devices,
    )


def _staggered_loop(
    n, l0, formulation, control, stress_goal_arr,
    pff_local_update, pff_driving_force, xi_flat, k_res_arr, Gc, elastic_op,
    eps_bar, d_init, H_init,
    toler_lin, maxiter_lin, toler_helm, maxiter_helm, eta, dt, d_thres,
    toler_st_abs, toler_st_rel, maxiter_st, early_exit: bool,
    mechanics: str = "linear",
    nl_local_update=None, nl_driving_force=None, state_init=None,
    toler_nr: float = 1e-8, maxiter_nr: int = 50, C0=None,
    accelerator: Accelerator | None = None, d_cap: float = 1.0, eps_init=None,
    line_search: int = 0, linear_solver: str = "cg",
    damage_bounds: str = "clip", irreversibility: str = "sweep",
    newton_kernels=None,
    eps_star=None,
    toler_outer=None,
    rise_abort: int = 0,
    warm_start: bool = False,
    accel_outer: bool = False,
    u_init=None,
    n_devices: int | None = None,
    toler_helm_abs: float = 0.0,
) -> PhaseFieldFractureIncrement:
    """
    The staggered loop shared by solve_phasefield_fracture (``early_exit``: Python break,
    float results) and solve_phasefield_fracture_fixed (always ``maxiter_st`` sweeps,
    array results, vmap/jit-safe).

    ``mechanics="linear"``: one EllipticSolver solve per sweep on the tangent
    frozen at the previous sweep's strain (the Amor split makes stress
    nonlinear in eps even at fixed d); eps_prev equals eps at convergence, so
    the fixed point is the consistent solution. ``"newton"``:
    solve_displacement_based_nonlinear for a stateful phase-field material, d
    passed as an argument of ``nl_local_update`` (tangent at fixed d, one
    compiled solve for every sweep). On that path:

    - ``state_init`` stays frozen across sweeps: re-running the return from the
      last ACCEPTED state, else plastic flow ratchets once per sweep.
    - delta / eps_bar_free warm-start the next sweep (recovered from eps:
      mean is the resolved macro strain, the rest the fluctuation); the first
      sweep splits ``eps_init`` the same way.
    - ``C0`` is a fixed elastic reference, kept only to save work: measured on
      cracks up to d = 0.9999 it changes no iteration count and no digit.
    """
    if mechanics not in ("linear", "newton"):
        raise ValueError(
            f"unknown mechanics {mechanics!r}, expected 'linear' or 'newton'"
        )
    if eps_star is not None and (mechanics != "linear" or formulation != "lippmann_schwinger"):
        raise NotImplementedError(
            "eps_star needs the linear (non-plastic) path with formulation='lippmann_schwinger', "
            f"got mechanics={mechanics!r}, formulation={formulation!r}")
    elastic_solver = (elastic_solver_from_op(formulation, n, elastic_op, xi_flat, control,
                                             toler_lin, maxiter_lin, n_devices=n_devices,
                                             toler_outer=toler_outer, accel_outer=accel_outer)
                      if mechanics == "linear" else None)
    d_st = d_init
    H_st = H_init
    u_st = u_init
    eps_bar_cur = None
    Nv = d_init.shape[0]
    control_arr = jnp.asarray(control, dtype=eps_bar.dtype)

    state_st = state_init
    iter_nr = None
    if eps_init is None:
        eps_prev = jnp.ones((3, 3, Nv)) * eps_bar[:, :, None]
        delta_st = None
        eps_bar_free_st = None
    else:
        # The mean/fluctuation split of each sweep's result; only the
        # stress-controlled part of the mean carries over.
        eps_prev = eps_init
        eps_bar_init = jnp.mean(eps_init, axis=-1)
        delta_st = eps_init - eps_bar_init[:, :, None]
        eps_bar_free_st = control_arr * eps_bar_init

    # One monitored stage per sweep, eager path only (no clock under jit/vmap).
    mon = get_monitor() if early_exit else Monitor(level=None)

    # One fixed point per increment: no history across increments; d_init is
    # the floor, or the extrapolation can un-crack voxels.
    if accelerator is not None:
        # The accelerator clamps to the same ceiling as the cap below.
        accelerator.bounds = (0.0, float(d_cap))
        accelerator.reset(floor=np.asarray(d_init))

    if maxiter_st < 1:
        raise ValueError(f"maxiter_st must be >= 1, got {maxiter_st}")
    nr_stall = 0
    nr_diverged = 0
    n_rise, err_last, err_min = 0, np.inf, np.inf
    mech_iterations = damage_iterations = 0
    for iter_st in range(1, maxiter_st + 1):
        with mon.stage("sweep", iter_st) as sw:
            d_prev_st = d_st

            if mechanics == "newton":
                assert nl_local_update is not None
                # state_on_failure="trial": a failed Newton otherwise returns the
                # increment-START state, and psi+ / W_p built from it make H jump on every
                # converged sweep (60^3 bi cell: a four-sweep cycle for 168 sweeps).
                eps, sigma, state_new, converged_mech, iter_nr, res_nr = (
                    solve_displacement_based_nonlinear(
                        n, xi_flat, eps_bar, nl_local_update, state_init,
                        toler_lin=toler_lin, maxiter_lin=maxiter_lin,
                        toler_nr=toler_nr, maxiter_nr=maxiter_nr, C0=C0,
                        delta_init=delta_st, eps_bar_free_init=eps_bar_free_st,
                        control=control, stress_goal=stress_goal_arr,
                        line_search=line_search, return_residual=True,
                        linear_solver=linear_solver, n_devices=n_devices,
                        local_args=(d_st,), kernels=newton_kernels,
                        state_on_failure="trial",
                    )
                )
                # Recover what that solver does not return, for the next
                # iteration's warm start and for PhaseFieldFractureIncrement -- see above.
                mech_status = SolveStatus(converged_mech, iter_nr, res_nr)
                eps_bar_cur = jnp.mean(eps, axis=-1)
                delta = eps - eps_bar_cur[:, :, None]
                delta_st = delta
                eps_bar_free_st = control_arr * eps_bar_cur
                state_st = state_new
            else:
                assert elastic_solver is not None
                # Warm start: a sweep changes C_eff near the crack tip alone, yet a
                # cold CG redoes the whole cell (LS with free surfaces: once per
                # outer correction). LS starts from the strain fluctuation, the
                # displacement formulation from its own unknown u.
                warm_kw: dict[str, Any] = {}
                warm_u = warm_start and isinstance(elastic_solver, DisplacementBasedSolver)
                if warm_start and isinstance(elastic_solver, LippmannSchwingerSolver):
                    if delta_st is None:
                        delta_st = jnp.zeros((3, 3, Nv), dtype=eps_bar.dtype)
                        eps_bar_free_st = control_arr * eps_bar
                    warm_kw = {"warm": (delta_st, eps_bar_free_st)}
                elif warm_u:
                    if u_st is None:
                        u_st = jnp.zeros((3, Nv), dtype=eps_bar.dtype)
                    if eps_bar_free_st is None:
                        eps_bar_free_st = control_arr * eps_bar
                    warm_kw = {"warm": (u_st, eps_bar_free_st)}
                if eps_star is None:
                    _, C_eff = pff_local_update(eps_prev, d_st)
                    mech_sol = elastic_solver.solve(C_eff, eps_bar, stress_goal_arr, **warm_kw)
                else:
                    # The Amor stress is 1-homogeneous in the elastic strain, so the
                    # tangent is also the secant: sigma = C_eff : eps - C_eff : eps*.
                    assert isinstance(elastic_solver, LippmannSchwingerSolver)
                    _, C_eff = pff_local_update(eps_prev - eps_star, d_st)
                    mech_sol = elastic_solver.solve(C_eff, eps_bar, stress_goal_arr,
                                                    prestress=as_stiffness(C_eff).apply(eps_star),
                                                    **warm_kw)
                eps, sigma, delta = mech_sol.grad, mech_sol.flux, mech_sol.delta
                eps_bar_cur, mech_status = mech_sol.grad_bar, mech_sol.status
                if warm_kw:
                    delta_st, eps_bar_free_st = delta, control_arr * eps_bar_cur
                    if warm_u:
                        u_st = mech_sol.potential
            eps_prev = eps
            converged_mech = mech_status.converged
            mech_iterations = mech_iterations + mech_status.iterations

            if mechanics == "newton":
                # From the materials: psi+ of the ELASTIC strain plus each phase's beta_p W_p.
                assert nl_driving_force is not None
                drive, psi_pos = nl_driving_force(eps, state_st)
            else:
                assert pff_driving_force is not None
                drive = pff_driving_force(eps if eps_star is None else eps - eps_star)
                psi_pos = drive
            if irreversibility == "increment":
                # History relative to the last accepted increment: a transient sweep cannot
                # ratchet H up permanently.
                H_st = update_history_hybrid(H_init, drive, d_init, d_thres=d_thres)
            else:
                H_st = update_history_hybrid(H_st, drive, d_prev_st, d_thres=d_thres)

            # Two different previous-damage fields:
            #
            # - the viscous reference d_n is d_init: with the previous sweep there the
            #   term vanishes at the fixed point and eta regularizes nothing (152^3 UD
            #   RVE, t 0.525 -> 0.625: Picard diverged; with d_init and eta 0.5 it
            #   converged in 5 sweeps).
            # - the irreversibility floor is the previous sweep: a floor at d_init lets
            #   damage heal below d_thres and a localizing crack cycles (seeded cube,
            #   eps_11 = 0.004: 22 monotone sweeps vs still cycling after 30). Price:
            #   overshoot is permanent, d >= D(d).
            #
            # At eta = 0 this is the original solve bit for bit.
            floor = d_init if irreversibility == "increment" else d_prev_st
            if damage_bounds == "solve":
                # Bound-constrained minimizer over floor <= d <= d_cap, from the current iterate.
                d_picard, damage = solve_damage_helmholtz_bounded(
                    H_st, xi_flat, n, l0, Gc, d_init, floor, d_cap,
                    toler_lin=toler_helm, maxiter_lin=maxiter_helm, eta=eta, dt=dt,
                    k=k_res_arr, x0=d_prev_st,
                )
            else:
                d_picard, damage = solve_damage_helmholtz_cg(
                    H_st, xi_flat, n, l0, Gc, d_init,
                    toler_lin=toler_helm, maxiter_lin=maxiter_helm, eta=eta, dt=dt, k=k_res_arr,
                    n_devices=n_devices, d_floor=floor, toler_abs=toler_helm_abs,
                )

                # Cap before the iterate, so fixed point and accelerator see the capped map.
                if d_cap < 1.0:
                    d_picard = jnp.minimum(d_picard, d_cap)
            damage_iterations = damage_iterations + damage.iterations

            # d_picard is G(d_prev_st); the accelerator recombines it with earlier
            # sweeps (bit-for-bit Picard without one).
            #
            # Floored at d_picard: NGMRES's negative weights can take back damage an
            # earlier sweep locked in, and the two floors cycle past the peak (60^3 mini
            # RVEs: d_max 0.975 -> 0.961 -> 0.975 for 20-40 sweeps). Flooring at
            # d_prev_st instead stalls. With d_picard every iterate makes at least
            # Picard's progress; overshoot is permanent, as for Picard.
            if accelerator is not None:
                cand = jnp.asarray(accelerator.step(d_prev_st, d_picard), dtype=d_picard.dtype)
                if irreversibility == "increment":
                    # Fixed point d = D(d) in [d_init, d_cap]: the iterate may step back below
                    # Picard, which damps a band-edge runaway.
                    d_st = jnp.clip(cand, d_init, d_cap)
                else:
                    d_st = jnp.maximum(cand, d_picard)
            else:
                d_st = d_picard

            # Converge on the PICARD residual: an accelerated step is deliberately
            # larger, and testing it would never terminate.
            diff = jnp.max(jnp.abs(d_picard - d_prev_st))
            if early_exit:
                # concrete Python float/bool -- fine outside vmap/jit (eager),
                # which is the only context solve_phasefield_fracture is ever called in.
                err_abs = float(diff)
                err_rel = float(diff / (jnp.max(jnp.abs(d_st)) + 1e-30))
                staggered_converged = err_abs < toler_st_abs or err_rel < toler_st_rel
                if mon.enabled("sweep"):
                    # Newton count and residual separate a cycling Newton from a slow fixed point.
                    nr_note = ("" if mechanics != "newton" else
                               f"  nr={iter_nr}  r_nr={res_nr:.1e}")
                    sw.note(f"err_abs={err_abs:.3e}  d_max={float(jnp.max(d_st)):.4f}  "
                            f"{format_status('mech', mech_status)}  {format_status('damage', damage)}{nr_note}")
                # Newton path: converged damage is not enough if this sweep's Newton failed
                # (the fold below would reject, and a cutback cannot fix an accuracy floor);
                # sweep again, warm (60^3 uni: 11 min of attempts thrown away otherwise).
                if staggered_converged and (mechanics != "newton" or bool(converged_mech)):
                    break
                # ...but at most _NR_STALL_SWEEPS times in a row: at a Newton floor just
                # above toler_nr re-sweeping never ends (90+ sweeps, ~3 h); the fold then
                # rejects and the stepper cuts back.
                nr_stall = nr_stall + 1 if staggered_converged else 0
                if nr_stall >= _NR_STALL_SWEEPS:
                    break
                # A rising error is the crack running at fixed load: a cutback converges
                # in 1-2 sweeps where the attempt would burn maxiter_st (spr 288 runs:
                # 14-63 % of the solve time). Twice the minimum spares a crack that
                # grows and arrests (hex_small: 2.0e-2 -> 1.1e-1 in 7 rising sweeps, then
                # converged; rise_abort <= 6 cuts that one back).
                n_rise = n_rise + 1 if err_abs > err_last else 0
                err_last, err_min = err_abs, min(err_min, err_abs)
                if rise_abort and n_rise >= rise_abort and err_abs > 2.0 * err_min:
                    mon.log("sweep", f"staggered error rose in {n_rise} consecutive sweeps "
                                     f"({err_min:.2e} -> {err_abs:.2e}) -- giving up on the increment")
                    break
                # A DIVERGED Newton is absorbing (each sweep warm-starts from the failed
                # iterate) and never reaches the guard above: tangled 152^3 PP RVE ran 80+
                # sweeps (26 h) at r up to 38. r > 1 is divergence; no accepted attempt in
                # sim/sim/12_mini_eta, 01_uni, 11_mini_square had a failure above r = 0.24.
                nr_diverged = (nr_diverged + 1
                               if mechanics == "newton" and not bool(converged_mech)
                               and res_nr > _NR_DIVERGED_RES else 0)
                if nr_diverged >= _NR_DIVERGED_SWEEPS:
                    mon.log("sweep", f"Newton diverged in {nr_diverged} consecutive "
                                     f"sweeps -- giving up on the increment")
                    break
            else:
                # Array-valued: no float()/bool() under vmap, every lane runs all sweeps.
                err_abs = diff
                err_rel = diff / (jnp.max(jnp.abs(d_st)) + 1e-30)
                staggered_converged = jnp.logical_or(err_abs < toler_st_abs, err_rel < toler_st_rel)

    if mechanics == "newton":
        assert state_st is not None
        eps_p_out, alpha_out, W_p_out = state_st
    else:
        eps_p_out = alpha_out = W_p_out = None
    if mechanics == "newton":
        # Newton path: fold the mechanical result into the increment's convergence,
        # so the stepper cuts back instead of accepting a non-equilibrium state
        # (observed as a small negative stress under tension). Linear path unchanged.
        if early_exit:
            staggered_converged = bool(staggered_converged) and bool(converged_mech)
        else:
            staggered_converged = jnp.logical_and(
                staggered_converged, jnp.asarray(converged_mech))
    mech = EllipticSolution(eps, sigma, delta, eps_bar if eps_bar_cur is None else eps_bar_cur,
                            mech_status._replace(iterations=mech_iterations), potential=u_st)
    return PhaseFieldFractureIncrement(
        mechanics=mech, d=d_st, H=H_st, psi_pos=psi_pos,
        damage=damage._replace(iterations=damage_iterations),
        staggered=SolveStatus(staggered_converged, iter_st, err_abs), err_rel=err_rel,
        eps_p=eps_p_out, alpha=alpha_out, W_p=W_p_out,
    )


def solve_phasefield_fracture_fixed(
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
    maxiter_lin:   int = 1000,
    toler_helm:   float = 1e-4,
    maxiter_helm: int = 300,
    eta:          float = 0.0,
    dt:           float = 1.0,
    d_thres:      float = 0.95,
    k_res:        float | jnp.ndarray | None = None,
    toler_st_abs: float = 1e-2,
    toler_st_rel: float = 1e-3,
    maxiter_st:   int = 200,
    eps_star:     jnp.ndarray | None = None,
) -> PhaseFieldFractureIncrement:
    """
    vmap/jit-safe solve_phasefield_fracture: always ``maxiter_st`` sweeps, no early exit,
    no convergence check (inspect ``.staggered.converged`` per batch lane).
    Parameters as solve_phasefield_fracture.
    """
    if formulation not in ("lippmann_schwinger", "displacement", "fourier_galerkin"):
        raise ValueError(
            f"unknown formulation {formulation!r}, expected 'lippmann_schwinger', "
            f"'displacement', or 'fourier_galerkin'"
        )
    # No stateful phase-field material here: its Newton solve concretizes its
    # residual and cannot be traced, which is all these _fixed entry points are for.
    if _has_plastic_pff(materials):
        raise ValueError(
            "solve_phasefield_fracture_fixed cannot take a stateful phase-field material "
            "(PhaseFieldDruckerPrager): its mechanical sub-solve is a Newton "
            "iteration whose residual is concretized to a Python float, so it "
            "cannot run under jax.jit or jax.vmap. Use solve_phasefield_fracture or "
            "solve_phasefield_fracture_incremental instead -- eager, with early exit and "
            "load-step cutback"
        )

    control = control if control is not None else _ZERO_CONTROL
    stress_goal_arr = jnp.zeros((3, 3)) if stress_goal is None else stress_goal

    pff_local_update = assemble_pff_local_update(materials, phase)
    pff_driving_force = assemble_pff_driving_force(materials, phase)
    xi_flat = build_freq_grid(n, L)
    k_res_arr = k_res_field(materials, phase) if k_res is None else k_res

    # Uniformity comes from the materials, not the phase-derived array (a
    # float() on that breaks under vmap). An explicit array Gc is used as given.
    if Gc is None:
        Gc = Gc_field(materials, phase)
        Gc_values = {float(m.Gc) for m in materials if m.Gc is not None}
        if len(Gc_values) == 1:
            Gc = Gc_values.pop()

    if formulation == "lippmann_schwinger":
        elastic_op = build_reference_green_operator(n, L, materials, scheme=scheme)
    elif formulation == "fourier_galerkin":
        elastic_op = build_galerkin_projector(n, L, scheme=scheme)
    else:
        elastic_op = None

    return _staggered_loop(
        n=n, l0=l0, formulation=formulation, control=control, stress_goal_arr=stress_goal_arr,
        pff_local_update=pff_local_update, pff_driving_force=pff_driving_force, xi_flat=xi_flat, k_res_arr=k_res_arr,
        Gc=Gc, elastic_op=elastic_op,
        eps_bar=eps_bar, d_init=d_init, H_init=H_init,
        toler_lin=toler_lin, maxiter_lin=maxiter_lin,
        toler_helm=toler_helm, maxiter_helm=maxiter_helm,
        eta=eta, dt=dt, d_thres=d_thres,
        toler_st_abs=toler_st_abs, toler_st_rel=toler_st_rel, maxiter_st=maxiter_st,
        early_exit=False, eps_star=eps_star,
    )


def solve_phasefield_fracture_incremental_fixed(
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
    maxiter_lin:   int = 1000,
    toler_helm:   float = 1e-4,
    maxiter_helm: int = 300,
    eta:          float = 0.0,
    d_thres:      float = 0.95,
    k_res:        float | jnp.ndarray | None = None,
    toler_st_abs: float = 1e-2,
    toler_st_rel: float = 1e-3,
    maxiter_st:   int = 200,
    eps_star:     jnp.ndarray | None = None,
) -> list[PhaseFieldFractureIncrement]:
    """
    vmap/jit-safe solve_phasefield_fracture_incremental(stepping="fixed"), built on
    solve_phasefield_fracture_fixed: a static number of steps, no cutbacks, never raises.
    Use it to vmap over RVE realizations (batch ``phase``).

    Returns
    -------
    list[PhaseFieldFractureIncrement], one per step (no IncrementResult bookkeeping);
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
        sol = solve_phasefield_fracture_fixed(
            n, L, phase, materials, t * eps_bar, l0, Gc, d, H,
            formulation=formulation, scheme=scheme, control=control, stress_goal=stress_goal,
            toler_lin=toler_lin, maxiter_lin=maxiter_lin,
            toler_helm=toler_helm, maxiter_helm=maxiter_helm,
            eta=eta, dt=dt_actual, d_thres=d_thres, k_res=k_res,
            toler_st_abs=toler_st_abs, toler_st_rel=toler_st_rel, maxiter_st=maxiter_st,
            eps_star=eps_star,
        )
        d, H = sol.d, sol.H
        results.append(sol)
    return results


def solve_phasefield_fracture_incremental(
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
    maxiter_lin:   int = 1000,
    toler_helm:   float = 1e-4,
    maxiter_helm: int = 300,
    eta:          float = 0.0,
    d_thres:      float = 0.95,
    k_res:        float | jnp.ndarray | None = None,
    toler_st_abs: float = 1e-2,
    toler_st_rel: float = 1e-3,
    maxiter_st:   int = 200,
    toler_nr:     float = 1e-8,
    maxiter_nr:   int = 50,
    line_search:  int = 0,
    linear_solver: str = "cg",
    damage_bounds: str = "clip",
    irreversibility: str = "sweep",
    accelerator:  str | Accelerator | None = None,
    accel_depth:  int = 5,
    accel_beta:   float = 1.0,
    d_cap:        float = 1.0,
    dt_step:      float | None = None,
    dt_init:      float = 0.1,
    dt_min:       float = 1e-4,
    dt_max:       float = 0.5,
    factor_inc:   float = 1.5,
    factor_dec:   float = 0.5,
    max_cutbacks: int = 5,
    max_steps:    int = 1000,
    observers:    Sequence[Observer] = (),
    state_init:   tuple | None = None,
    eps_init:     jnp.ndarray | None = None,
    t_start:      float = 0.0,
    first_step:   int = 1,
    eps_star:     jnp.ndarray | None = None,
    toler_outer:  float | None = None,
    rise_abort:   int = 0,
    snap_maxiter_st: int = 0,
    warm_start:   bool = False,
    accel_outer:  bool = False,
    n_devices:    int | None = None,
    toler_helm_abs: float = 0.0,
) -> list[IncrementResult[PhaseFieldFractureIncrement]]:
    """
    solve_phasefield_fracture, load-stepped via problems.utils.incremental (as solve_elastic).

    (d, H), the plastic state, the last strain (the next increment's warm
    start) and t_prev advance in an internal observer that runs before
    ``observers``, once per accepted increment: cutback attempts must all
    start from the last accepted state. The damage viscosity step is the
    actual increment ``t - t_prev``, not ``dt_step``.

    ``snap_maxiter_st`` > 0 (automatic stepping): an increment at ``dt_min`` gets
    this many sweeps instead of ``maxiter_st`` and no ``rise_abort``, so an
    unstable crack runs to arrest at fixed load once the cutbacks have located
    its onset; 0 = off (the stepper raises there).

    Parameters as solve_phasefield_fracture plus the load-stepping arguments and
    ``observers`` of solve_elastic; ``dt_step`` is the load increment
    (``dt`` here means the viscosity step). ``accelerator`` is a name for
    solvers.fixed_point.anderson.build_accelerator (with ``accel_depth``,
    ``accel_beta``) or an accelerator object.

    Checkpoint / restart: ``IncrementalWriter(..., checkpoint=True)`` writes
    each increment's ``optional_fields`` (history, eps_p) and its step ``dt``;
    utils.io.reader.read_phasefield_fracture_checkpoint reads them back. A restart from
    increment k passes ``d_init``/``H_init``, ``state_init`` = (eps_p, alpha,
    W_p), ``eps_init``, ``t_start`` = its t and ``first_step`` = k + 1, with
    stepping="automatic" and ``dt_init = min(dt_k * factor_inc, dt_max)`` to
    reproduce the original run to round-off.

    Returns
    -------
    list[IncrementResult]; ``.solution`` is a PhaseFieldFractureIncrement
    """
    if (t_start != 0.0 or first_step != 1) and stepping != "automatic":
        raise ValueError(
            f"a restart (t_start={t_start}, first_step={first_step}) needs "
            f"stepping='automatic', got {stepping!r} -- 'fixed' and 'single' lay "
            "their increments out from t = 0"
        )
    if accelerator is None or isinstance(accelerator, str):
        kw: dict[str, Any] = {"depth": accel_depth}
        if accelerator is not None and str(accelerator).lower() == "anderson":
            kw["beta"] = accel_beta
        accel = build_accelerator(accelerator, **kw)
    else:
        accel = accelerator
    if accel is not None:
        print(f"Solver : staggered accelerator = {accel!r}")

    _state = {
        "d": d_init, "H": H_init, "t_prev": float(t_start),
        "plastic": None if state_init is None else tuple(jnp.asarray(a) for a in state_init),
        "eps": None if eps_init is None else jnp.asarray(eps_init),
        "u": None,
    }

    setup = prepare_phasefield_fracture(
        n, L, phase, materials, Gc=Gc, k_res=k_res, formulation=formulation,
        scheme=scheme, control=control, maxiter_lin=maxiter_lin,
        linear_solver=linear_solver, n_devices=n_devices)

    def solve_fn(t: float) -> PhaseFieldFractureIncrement:
        # Snap step: at the dt floor a cutback cannot help any more (the load is
        # resolved to dt_min), so the unstable crack is left to run at fixed load
        # until it arrests -- many sweeps, and no rise_abort (a running crack IS a
        # rising error). A stable floor step still ends after its 1-2 sweeps.
        dt_cur = t - _state["t_prev"]
        snap = (snap_maxiter_st > 0 and stepping == "automatic"
                and dt_cur <= dt_min * (1.0 + 1e-9))
        if snap:
            get_monitor().note(f"snap budget {snap_maxiter_st} sweeps", kind="solve")
        sol = solve_phasefield_fracture(
            n, L, phase, materials, t * eps_bar, l0, Gc, setup=setup,
            d_init=_state["d"], H_init=_state["H"],
            formulation=formulation, scheme=scheme, control=control, stress_goal=stress_goal,
            toler_lin=toler_lin, maxiter_lin=maxiter_lin,
            toler_helm=toler_helm, maxiter_helm=maxiter_helm,
            eta=eta, dt=dt_cur, d_thres=d_thres, k_res=k_res,
            toler_st_abs=toler_st_abs, toler_st_rel=toler_st_rel,
            maxiter_st=snap_maxiter_st if snap else maxiter_st,
            state_init=_state["plastic"], toler_nr=toler_nr, maxiter_nr=maxiter_nr,
            line_search=line_search, linear_solver=linear_solver,
            damage_bounds=damage_bounds, irreversibility=irreversibility,
            accelerator=accel, d_cap=d_cap, eps_init=_state["eps"], eps_star=eps_star,
            toler_outer=toler_outer, rise_abort=0 if snap else rise_abort,
            warm_start=warm_start, accel_outer=accel_outer, u_init=_state["u"],
            n_devices=n_devices, toler_helm_abs=toler_helm_abs,
        )
        if accel is not None:
            get_monitor().note(f"accel={accel.n_accelerated}/{accel.n_steps}  rej={accel.n_rejected}",
                               kind="solve")
        return sol

    def advance(result: IncrementResult[PhaseFieldFractureIncrement]) -> None:
        sol = result.solution
        _state["d"] = sol.d
        _state["H"] = sol.H
        _state["t_prev"] = result.t
        _state["eps"] = sol.eps
        _state["u"] = sol.mechanics.potential
        if sol.plastic:
            _state["plastic"] = (sol.eps_p, sol.alpha, sol.W_p)

    return solve_stepping(
        solve_fn, stepping, [advance, *observers], dt_step=dt_step,
        dt_init=dt_init, dt_min=dt_min, dt_max=dt_max, factor_inc=factor_inc,
        factor_dec=factor_dec, max_cutbacks=max_cutbacks, max_steps=max_steps,
        **({"t_start": t_start, "first_step": first_step} if stepping == "automatic" else {}),
    )
