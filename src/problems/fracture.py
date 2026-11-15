"""
Wiring layer AND staggered driver for the fracture problem: mechanics +
AT2 phase-field damage on a phase-labelled periodic voxel grid, for one
prescribed macroscopic strain (one time increment).

The staggered fixed-point loop lives here rather than in solvers/ -- it's
not itself a reusable numerical algorithm the way solvers.krylov.cg.cg_solve
or solve_lippmann_schwinger are; it's specific composition of *this*
problem's physics choices (AT2 degradation, Amor split, hybrid
irreversibility). Keeping it here keeps solvers/ to its usual habit
(operate on prepared C_field/elastic_op/xi_flat arrays, no materialmodels
imports, no knowledge of "which degradation law" or "which energy split")
and keeps materialmodels/ imports confined to the one layer that's already
allowed to know about them.

Scope of this first pass, matching what's actually built on the
materialmodels/ and solvers/ stacks so far:
- Amor driving-force split, AT2 degradation, hybrid irreversibility --
  the two single-notch-plate benchmarks' scheme (Schneider & Kaestner 2025,
  doi:10.1111/ffe.14553). Gc may be homogeneous (a scalar, or a uniform
  per-material gather) or heterogeneous (a genuinely varying per-voxel
  field) -- solve_fracture dispatches to solvers.elliptic.scalar's
  solve_damage_helmholtz_cg or solve_damage_helmholtz_cg_het accordingly;
  see that module's docstring for why these solve different equations, not
  the same one at different generality.
- Damage/history (d, H) are carried across increments by the *caller*
  (this function takes d_init/H_init and returns d/H, it doesn't own the
  time-stepping loop) -- same division of responsibility as solve_mechanics
  not owning load-stepping either.
- ``control`` (mixed macroscopic strain/stress BC) only has meaning for
  formulation="displacement", mirroring problems/mechanics.py -- see that
  module's docstring for why lippmann_schwinger can't do it.
"""

import utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

from typing import Callable, NamedTuple, Tuple, cast

import jax
import jax.numpy as jnp
import numpy as np

from materialmodels.assembly import (assemble_C_field,
                                     assemble_inelastic_pff_local_update,
                                     assemble_pff_local_update)
from materialmodels.phasefield.degradation import Gc_field, k_res_field
from materialmodels.phasefield.driving_force import lame_field, strain_energy_amor_split, update_history_hybrid
from operators.galerkin import build_galerkin_projector
from operators.green import build_freq_grid, build_reference_green_operator
from post.fields import compute_displacement, field_to_grid, to_voigt, von_mises
from problems.incremental import IncrementResult, solve_automatic, solve_fixed, solve_path
from problems.mechanics import build_newton_kernels, solve_displacement_based_nonlinear
from solvers.damage.anderson import build_accelerator
from solvers.elliptic.scalar import (solve_damage_helmholtz_bounded, solve_damage_helmholtz_cg,
                                     solve_damage_helmholtz_cg_het)
from solvers.elliptic.vector.displacement_based import solve_displacement_based
from solvers.elliptic.vector.fourier_galerkin import solve_fourier_galerkin
from solvers.elliptic.vector.lippmann_schwinger import solve_lippmann_schwinger, solve_lippmann_schwinger_mixed_bc
from solvers.elliptic.vector.mixed_bc import _ZERO_CONTROL
from solvers.solution import FractureSolution
from utils.io.xdmf_writer import IncrementalWriter
from utils.monitor import Monitor, get_monitor

# Consecutive sweeps with a converged damage field but a failed Newton solve
# after which _staggered_loop gives up on the increment -- see the comment at
# its use.
_NR_STALL_SWEEPS = 10   # Newton converged ~1 sweep in 4 at its floor on the bi cell;
                        # at 5, P(premature give-up) ~ 0.75^5 = 24%, at 10 ~ 6%
# Consecutive sweeps whose Newton DIVERGED (failed with relative residual
# above _NR_DIVERGED_RES) after which _staggered_loop gives up on the increment,
# whatever the damage residual is doing -- see the comment at its use.
_NR_DIVERGED_SWEEPS = 3
_NR_DIVERGED_RES    = 1.0


def _has_plastic_pff(materials) -> bool:
    """
    Whether any material is a STATEFUL phase-field material, i.e. carries
    plastic state as well as reacting to damage
    (materialmodels.phasefield.drucker_prager.PhaseFieldDruckerPrager).

    Duck-typed on ``driving_force_field``, the same marker
    materialmodels.assembly.assemble_inelastic_pff_local_update dispatches on
    -- so a future coupled model needs no edit here either. Static (plain
    Python over the materials list), never traced.
    """
    return any(hasattr(m, "driving_force_field") for m in materials)


def _require_newton_compatible(formulation: str, materials) -> None:
    """Raise for the combinations the nonlinear mechanical path cannot do."""
    if formulation != "displacement":
        names = [str(m) for m in materials if hasattr(m, "driving_force_field")]
        raise ValueError(
            f"formulation={formulation!r} cannot be used with a stateful "
            f"phase-field material ({names[0]}) -- its mechanical sub-solve is "
            "a Newton iteration on the true heterogeneous tangent, which only "
            "the displacement-based formulation provides; the "
            "lippmann_schwinger reference-medium form has no nonlinear path. "
            "Use formulation='displacement'"
        )


class FractureSetup(NamedTuple):
    """
    Everything solve_fracture derives from the PROBLEM DEFINITION alone --
    grid, phases, materials, formulation, boundary-condition mask -- and that
    therefore does not change from one load increment to the next. Built by
    ``prepare_fracture``; see there.
    """
    key:              tuple            # what it was built for, checked by solve_fracture
    mechanics:        str              # "newton" | "linear"
    nl_local_update:  Callable | None  # newton: (eps, state, d) -> (sigma, C_tan, new_state)
    nl_driving_force: Callable | None  # newton: jitted (eps, state) -> (drive, psi_pos)
    state0:           tuple | None     # newton: virgin plastic state
    C0:               jnp.ndarray | None  # newton: fixed elastic reference of the CG preconditioner
    newton_kernels:   object | None    # newton: problems.mechanics.NewtonKernels
    pff_local_update: Callable | None  # linear: (eps, d) -> (sigma, C_tan)
    lam_vox:          jnp.ndarray
    mu_vox:           jnp.ndarray
    xi_flat:          jnp.ndarray
    k_res_arr:        jnp.ndarray | float
    Gc:               jnp.ndarray | float
    Gc_heterogeneous: bool
    elastic_op:       object | None    # reference Green operator / Galerkin projector


def _setup_key(n, formulation, control, maxiter_cg, linear_solver):
    return (tuple(int(v) for v in n), formulation,
            tuple(tuple(int(c) for c in row) for row in control),
            int(maxiter_cg), linear_solver)


def prepare_fracture(
    n:             Tuple[int, ...],
    L:             Tuple[float, ...],
    phase:         jnp.ndarray,
    materials:     list,
    Gc:            float | jnp.ndarray | None = None,
    k_res:         float | jnp.ndarray | None = None,
    formulation:   str = "lippmann_schwinger",
    scheme:        str = "rotated",
    control:       Tuple[Tuple[int, ...], ...] | None = None,
    maxiter_cg:    int = 1000,
    linear_solver: str = "cg",
) -> FractureSetup:
    """
    Build, ONCE, what every increment of a fracture run shares: the per-phase
    material callables, the frequency grid, the Gc / k_res / Lame fields, the
    reference operator and -- for a stateful phase-field material -- the
    compiled Newton kernels and the jitted driving force.

    Pass the result as solve_fracture's ``setup``. solve_fracture_incremental
    does; a caller driving solve_fracture increment by increment should too.
    Without it solve_fracture builds its own on every call, which is correct
    but repeats this work per increment, and on the Newton path recompiles
    the mechanical solve each time (problems.mechanics.NewtonKernels).

    Why this matters on the Newton path: the mechanical sub-solve's compiled
    functions are cached per constitutive callable. The staggered loop used to
    build a new callable per SWEEP, closing over the current damage field, so
    every sweep traced and compiled afresh (3.5-22 s per sweep at 24^3, 44-83 %
    of its time; FINDINGS.md F20). Here the callable is built once and takes
    the damage field as an argument.

    Parameters are solve_fracture's own, and must be the ones it is then
    called with (the ones that shape compiled code are checked).
    """
    if formulation not in ("lippmann_schwinger", "displacement", "fourier_galerkin"):
        raise ValueError(
            f"unknown formulation {formulation!r}, expected 'lippmann_schwinger', "
            f"'displacement', or 'fourier_galerkin'"
        )
    control = control if control is not None else _ZERO_CONTROL

    # A stateful phase-field material (PhaseFieldDruckerPrager) makes the
    # mechanical sub-problem genuinely nonlinear and path-dependent, so the
    # frozen-tangent linear solve cannot represent it at all -- switch to the
    # Newton driver. Decided from `materials`, which is static Python, so no
    # new config key is needed; see _staggered_loop for the two paths.
    mechanics = "newton" if _has_plastic_pff(materials) else "linear"
    if mechanics == "newton":
        _require_newton_compatible(formulation, materials)
        update, drive, state0 = assemble_inelastic_pff_local_update(materials, phase)

        def nl_local_update(eps_field, state, d_field):
            # The (eps, state, *local_args) signature the Newton solver calls.
            # d is its ARGUMENT, never captured: one function object, and one
            # compilation, for every sweep of every increment.
            return update(eps_field, d_field, state)

        nl_driving_force = jax.jit(drive)
        # Fixed elastic reference for the CG preconditioner -- see
        # _staggered_loop's docstring for why not the default.
        C0 = jnp.mean(assemble_C_field(materials, phase), axis=-1)
        newton_kernels = build_newton_kernels(
            n, nl_local_update, control=control, maxiter_lin=maxiter_cg,
            linear_solver=linear_solver)
        pff_local_update = None
    else:
        nl_local_update = nl_driving_force = state0 = C0 = newton_kernels = None
        pff_local_update = assemble_pff_local_update(materials, phase)

    lam_vox, mu_vox = lame_field(materials, phase)
    xi_flat = build_freq_grid(n, L)
    k_res_arr = k_res_field(materials, phase) if k_res is None else k_res

    if Gc is None:
        Gc = Gc_field(materials, phase)
    # A per-voxel Gc that happens to be uniform collapses to the cheaper,
    # exact-preconditioner homogeneous solver -- only a genuinely varying
    # Gc needs the 3x-FFT divergence-form one (see solvers.elliptic.scalar).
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

    return FractureSetup(
        key=_setup_key(n, formulation, control, maxiter_cg, linear_solver),
        mechanics=mechanics, nl_local_update=nl_local_update,
        nl_driving_force=nl_driving_force, state0=state0, C0=C0,
        newton_kernels=newton_kernels, pff_local_update=pff_local_update,
        lam_vox=lam_vox, mu_vox=mu_vox, xi_flat=xi_flat, k_res_arr=k_res_arr,
        Gc=Gc, Gc_heterogeneous=Gc_heterogeneous, elastic_op=elastic_op,
    )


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
    state_init:   object | None = None,
    toler_nr:     float = 1e-8,
    maxiter_nr:   int = 50,
    accelerator:  object | None = None,
    d_cap:        float = 1.0,
    eps_init:     jnp.ndarray | None = None,
    line_search:  int = 0,
    linear_solver: str = "cg",
    damage_bounds: str = "clip",
    irreversibility: str = "sweep",
    setup:        FractureSetup | None = None,
) -> FractureSolution:
    """
    Solve one staggered mechanics<->phase-field increment under a
    prescribed macroscopic strain (and, for formulation="displacement",
    optionally mixed strain/stress control).

    Per staggered iteration
    ------------------------
        1. Degraded tangent:   C_eff = pff_local_update(eps_prev, d) -- per-
                                material stress/tangent (materialmodels.
                                assembly.assemble_pff_local_update), evaluated
                                at the PREVIOUS iteration's eps (frozen-
                                tangent scheme -- see _staggered_loop's
                                docstring for why)
        2. Mechanical solve:   (eps, sigma) = solve_lippmann_schwinger(C_eff, ...),
                                solve_fourier_galerkin(C_eff, ...), or
                                solve_displacement_based(C_eff, ...)
        3. Driving force:      psi+ from the undegraded Amor split
        4. History update:     hybrid irreversibility (Steinke & Kaliske 2019)
        5. Damage solve:       d = solve_damage_helmholtz_cg(H, ...)
        6. Converged?          max|d_new - d_old| < toler_st_abs (or relative)

    Parameters
    ----------
    n, L        : grid shape and physical domain size
    phase       : (Nv,) int      phase index per voxel (0-based)
    materials   : list           each implements .elastic_stiffness_tensor(), .lam, .mu
                  (see materialmodels.elastic.isotropic.LinearElasticIsotropic)
    eps_bar     : (3, 3)         prescribed macroscopic strain for this increment;
                  entries where ``control == 1`` are ignored (solved for instead)
    l0          : phase-field length scale
    Gc          : critical energy release rate. None gathers each material's
                  own .Gc per-phase (see materialmodels.phasefield.
                  degradation.Gc_field -- raises if any present material's
                  .Gc is unset). Pass a scalar to use one value for every
                  phase, or an explicit (Nv,) array for a field not tied to
                  materials (e.g. a smoothly-varying one). A uniform Gc
                  (scalar, or an array/gather that happens to be uniform)
                  uses the cheaper homogeneous solver
                  (solve_damage_helmholtz_cg); a genuinely varying one uses
                  the divergence-form heterogeneous solver
                  (solve_damage_helmholtz_cg_het) -- see that module's
                  docstring for why these solve different equations.
    d_init      : (Nv,)          damage carried in from the previous increment
    H_init      : (Nv,)          history variable carried in from the previous increment
    formulation : "lippmann_schwinger" (reference-medium; mixed BC via an
                  outer iterative correction, Michel et al 1999, see
                  solvers.elliptic.vector.lippmann_schwinger.
                  solve_lippmann_schwinger_mixed_bc and notes/controll.md),
                  "displacement" (true heterogeneous tangent, supports mixed
                  BC via a bordered CG system), or "fourier_galerkin"
                  (Vondrejc et al 2014 -- no reference medium, supports mixed
                  BC via the DC-bin identity scheme, Lucarini & Segurado
                  2019a; see operators.galerkin.GalerkinProjector and
                  solvers.elliptic.vector.mixed_bc)
    scheme      : "standard" (GreenOperatorBasic / GalerkinProjector, standard) or
                  "rotated" (GreenOperatorWillot / GalerkinProjector, rotated)
                  -- used by formulation="lippmann_schwinger" and "fourier_galerkin"
    control     : (3, 3) 0/1 mask, 1 = stress-controlled, 0 = strain-controlled.
                  None (default) = pure strain BC (all zero). Supported by
                  all three formulations.
    stress_goal : (3, 3) macroscopic target stress, used only on
                  ``control``-marked entries
    toler_lin, maxiter_cg     : mechanical CG tolerance / iteration cap
    toler_helm, maxiter_helm  : damage CG tolerance / iteration cap
    eta, dt                  : viscous regularisation of the damage equation,
                                (eta/dt)*(d - d_init) with d_init the
                                increment's starting damage. It is what
                                makes a load cutback stabilize a softening
                                increment: the staggered map's gain falls as
                                eta/dt grows. With eta ~ 0 an unstable
                                increment diverges at any dt -- see the
                                damage-solve comment in _staggered_loop.
                                A MODELLING choice, not a free solver knob:
                                it makes damage rate-dependent, with a lag
                                of roughly eta/(Gc/l0) in units of dt. dt
                                is the LOAD FRACTION here, so the same eta
                                means a different strain lag when eps_bar
                                changes
    d_thres                  : hybrid irreversibility threshold
    k_res                    : AT2 residual stiffness. None (default) gathers
                                each material's own .k_res per-phase (see
                                materialmodels.phasefield.degradation.k_res_field
                                -- e.g. LinearElasticIsotropic(..., k_res=1.0)
                                for a damage-immune phase). Pass a scalar or an
                                explicit (Nv,) array to override the per-phase
                                gather entirely (e.g. a smoothly-varying field).
    toler_st_abs, toler_st_rel, maxiter_st : staggered fixed-point convergence
    d_cap       : float, ceiling on the damage field. 1.0 (default) is the
                  unmodified AT2 model, where a fully cracked voxel keeps only
                  ``k_res`` of its stiffness (1e-6 by default).

                  Below 1 this is a CONDITIONING regularization, and a
                  deliberate modelling change: a crack retains
                  g(d_cap) = (1 - d_cap)^2 + k_res of its stiffness, so at
                  d_cap = 0.975 that is 6.3e-4 -- roughly 600x stiffer than
                  k_res. The point is the tangent. As d -> 1 the degraded
                  tangent collapses toward k_res*C and the mechanical Newton
                  solve stops converging (the failure documented at length in
                  materialmodels/phasefield/drucker_prager.py, whose cause is
                  not established); holding d below 1 keeps the operator
                  non-degenerate.

                  The cost is physical: the crack never fully opens, so it
                  transmits a small spurious stress and the dissipated energy
                  is slightly under-counted. Choose d_cap as loose as the
                  solve tolerates -- it trades fidelity for solvability, and
                  a result obtained with it should say so.
    accelerator : staggered accelerator instance (solvers.damage.anderson) or
                  None for plain Picard.
    eps_init    : (3, 3, Nv) or None -- the strain field the FIRST staggered
                  sweep starts from, normally the previous accepted
                  increment's converged ``eps``. None (default) starts from
                  the uniform ``eps_bar``, with zero strain on every
                  stress-controlled direction.

                  On the newton path this is the Newton initial guess, and
                  it is not optional in practice. Measured on the 40^3
                  two-fibre cell (configs/simulation/
                  fracture_rve_square_2fibre_hotgap_transverse.yaml), t = 0.41
                  -> 0.45: from the uniform guess, which also drops the
                  converged -1.5% lateral contraction, the first Newton step
                  moves the strain by up to 0.17, flips every matrix voxel
                  into hydrostatic compression, and Newton then locks into a
                  period-2 cycle (residual 1.8e6 <-> 2.1e6) for all 30
                  iterations, sweep after sweep -- 29 sweeps, 1213 s, not
                  converged. From the previous increment's strain the same
                  increment converges in 5 sweeps of 4-6 Newton iterations
                  each, 51 s. On the linear path it is the frozen-tangent
                  evaluation point of the first sweep (see _staggered_loop).
    linear_solver : newton path only -- "cg" (default), "cg_best" (CG that
                  returns its smallest-residual iterate when it hits
                  maxiter_cg) or "gmres", the Krylov method of each Newton
                  correction; see problems.mechanics.
                  solve_displacement_based_nonlinear.
    damage_bounds : "clip" (default) or "solve". How the damage subproblem
                  meets its bounds (irreversibility floor below, d_cap above).
                  "clip" solves it unconstrained and clips, which is not the
                  minimiser once a bound is active: the neighbours of a held
                  voxel still see its unclipped value through the diffusion
                  term. "solve" solves the bound-constrained problem
                  (solvers.elliptic.scalar.solve_damage_helmholtz_bounded).
                  See sim/sim/14_root_cause/README.md, I2.
    irreversibility : "sweep" (default) or "increment". What the floor and
                  the hybrid history refer to. "sweep": the previous staggered
                  sweep, so damage only grows sweep by sweep and an accepted
                  state satisfies d >= D(d) -- path-dependent, and any overshoot
                  (accelerator, failed Newton) is permanent. "increment": the
                  increment's start, d >= d_init and H = max(H_init, D) where
                  d_init >= d_thres, so an accepted state is the fixed point
                  d = D(d) itself; the accelerator's iterate is then projected
                  onto [d_init, d_cap] instead of floored at the Picard one,
                  i.e. it may step back. Meant for damage_bounds="solve". See
                  sim/sim/14_root_cause/README.md, I3.
    line_search : newton path only -- max step halvings of the backtracking
                  line search in problems.mechanics.
                  solve_displacement_based_nonlinear. 0 (default) takes full
                  Newton steps. In a cracked RVE the tangent is indefinite in
                  partly damaged compressed matrix voxels and CG stops at its
                  cap with relres 0.1-1, so full steps overshoot: measured on
                  the 60^3 bi cell (sim/sim/12_mini_eta, eps_22 2.05 ->
                  2.25%), the residual zigzagged (6.6e-4 -> 3.6e-3 -> 3.3e-4
                  -> ...) and Newton missed 1e-6 in 30 iterations in every
                  sweep from the second on. With 4 halvings it fell
                  monotonically and converged in all three sweeps tested.
    setup       : FractureSetup from ``prepare_fracture`` for this same
                  problem (n, L, phase, materials, Gc, k_res, formulation,
                  scheme, control, maxiter_cg, linear_solver), to share the
                  per-run preparation and the compiled mechanical solve
                  across increments. None (default) prepares it for this
                  call alone.

    Returns
    -------
    FractureSolution(eps, sigma, delta, d, H, psi_pos, converged_mech,
    converged_helm, converged_staggered, iter_staggered, err_abs, err_rel,
    eps_bar)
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

    # Materials, fields, operators and the compiled mechanical solve: the
    # per-run preparation, shared across increments when the caller hands it
    # in (prepare_fracture), built here for this call alone otherwise.
    if setup is None:
        setup = prepare_fracture(
            n, L, phase, materials, Gc=Gc, k_res=k_res, formulation=formulation,
            scheme=scheme, control=control, maxiter_cg=maxiter_cg,
            linear_solver=linear_solver)
    elif setup.key != _setup_key(n, formulation, control, maxiter_cg, linear_solver):
        raise ValueError(
            "setup was prepared for a different problem than this call: "
            f"(n, formulation, control, maxiter_cg, linear_solver) = {setup.key}, "
            f"called with {_setup_key(n, formulation, control, maxiter_cg, linear_solver)}")
    if setup.mechanics == "newton" and state_init is None:
        state_init = setup.state0

    return _staggered_loop(
        n=n, l0=l0, formulation=formulation, control=control, stress_goal_arr=stress_goal_arr,
        pff_local_update=setup.pff_local_update, lam_vox=setup.lam_vox, mu_vox=setup.mu_vox,
        xi_flat=setup.xi_flat, k_res_arr=setup.k_res_arr,
        Gc=setup.Gc, Gc_heterogeneous=setup.Gc_heterogeneous, elastic_op=setup.elastic_op,
        eps_bar=eps_bar, d_init=d_init, H_init=H_init,
        toler_lin=toler_lin, maxiter_cg=maxiter_cg,
        toler_helm=toler_helm, maxiter_helm=maxiter_helm,
        eta=eta, dt=dt, d_thres=d_thres,
        toler_st_abs=toler_st_abs, toler_st_rel=toler_st_rel, maxiter_st=maxiter_st,
        early_exit=True,
        mechanics=setup.mechanics, nl_local_update=setup.nl_local_update,
        nl_driving_force=setup.nl_driving_force, state_init=state_init,
        toler_nr=toler_nr, maxiter_nr=maxiter_nr, C0=setup.C0,
        newton_kernels=setup.newton_kernels,
        accelerator=accelerator, d_cap=d_cap, eps_init=eps_init,
        line_search=line_search, linear_solver=linear_solver,
        damage_bounds=damage_bounds, irreversibility=irreversibility,
    )


def _staggered_loop(
    n, l0, formulation, control, stress_goal_arr,
    pff_local_update, lam_vox, mu_vox, xi_flat, k_res_arr, Gc, Gc_heterogeneous, elastic_op,
    eps_bar, d_init, H_init,
    toler_lin, maxiter_cg, toler_helm, maxiter_helm, eta, dt, d_thres,
    toler_st_abs, toler_st_rel, maxiter_st, early_exit: bool,
    mechanics: str = "linear",
    nl_local_update=None, nl_driving_force=None, state_init=None,
    toler_nr: float = 1e-8, maxiter_nr: int = 50, C0=None,
    accelerator=None, d_cap: float = 1.0, eps_init=None,
    line_search: int = 0, linear_solver: str = "cg",
    damage_bounds: str = "clip", irreversibility: str = "sweep",
    newton_kernels=None,
) -> FractureSolution:
    """
    The mechanics<->damage staggered fixed-point loop shared by solve_fracture
    (early_exit=True: Python-level break on convergence, err_abs/err_rel/
    converged_staggered as concrete Python float/bool -- exactly
    solve_fracture's original inline behaviour, moved here unchanged) and
    solve_fracture_fixed (early_exit=False: always runs exactly maxiter_st
    iterations, err_abs/err_rel/converged_staggered kept as JAX arrays
    throughout -- no float()/bool() concretization, no data-dependent Python
    control flow, so this path is safe under jax.vmap/jax.jit).

    Frozen-tangent mechanical sub-solve: ``pff_local_update``
    (materialmodels.assembly.assemble_pff_local_update) is evaluated at
    ``eps_prev`` -- the PREVIOUS staggered iteration's converged strain,
    seeded from eps_bar before the first iteration -- rather than the
    current, still-unknown ``eps``. A PhaseFieldIsotropic material's stress
    is nonlinear in eps even at fixed d (the Amor split), so a fully
    consistent tangent would need eps itself, which only the mechanical
    solve about to run produces; freezing it at the previous iterate keeps
    this loop's linear CG solvers (solve_lippmann_schwinger/
    solve_fourier_galerkin/solve_displacement_based) usable unchanged instead
    of a nonlinear
    Newton-CG mechanical sub-solve, exactly mirroring how ``d`` is already
    frozen within one mechanical solve and only updated once per staggered
    iteration. ``eps_prev`` is refreshed every iteration, so the loop still
    converges to the fully self-consistent solution at staggered
    convergence (eps_prev == eps there). Materials without ``psi_split``
    (plain LinearElasticIsotropic) ignore eps_prev entirely in
    ``pff_local_update``'s fallback branch, so this changes nothing for an
    all-elastic ``materials`` list.

    ``mechanics`` picks the mechanical sub-solve. "linear" is exactly the
    behaviour described above, unchanged:

    - "linear" -- one linear CG solve against the frozen degraded tangent
      (solve_lippmann_schwinger / solve_displacement_based).
    - "newton" -- problems.mechanics.solve_displacement_based_nonlinear, for a
      materials list holding a stateful phase-field material
      (materialmodels.phasefield.drucker_prager.PhaseFieldDruckerPrager),
      whose stress is genuinely path-dependent and so cannot be reached by a
      frozen-tangent linear solve at all. ``d`` is still frozen per sub-solve:
      it is handed to that solver as an extra ARGUMENT of ``nl_local_update``
      (its ``local_args``), so the tangent it differentiates is dsigma/deps
      at fixed d -- the right one here -- and the compiled solve
      (``newton_kernels``) is the same for every sweep. Closing over d in a
      per-sweep callable instead, as this loop used to, recompiled the
      mechanical solve every sweep (see prepare_fracture).

    Three things the "newton" branch has to get right, all about WHICH state
    each solve starts from:

    - ``state_init`` stays FROZEN across the whole staggered loop. Every
      staggered iteration re-runs the return mapping from the increment's last
      ACCEPTED plastic state, never from the previous staggered iterate's.
      Same argument, one level up, as the frozen-state comment inside
      solve_displacement_based_nonlinear's own Newton loop: advancing it per
      iteration ratchets plastic flow once per iteration and the stress drifts
      under the fixed point.
    - ``delta``/``eps_bar_free`` ARE carried across staggered iterations, as a
      warm start -- d changes between iterations and eps changes with it, so
      the previous iterate is much the better guess. Both are recovered from
      the returned eps, since that solver returns neither: delta is zero-mean
      by construction and eps0 = eps_bar*(1 - control), so mean(eps) is the
      resolved macroscopic strain and eps - mean(eps) the fluctuation. The
      first sweep takes the same split of ``eps_init``, the previous
      increment's strain -- see solve_fracture's docstring for what starting
      it from the uniform eps_bar instead does to Newton.
    - ``C0`` is passed as a FIXED elastic reference, which saves rebuilding and
      inverting the preconditioner every Newton iteration. It was expected to
      also help conditioning as the crack grows -- the default rebuilds from
      the voxel-mean of a partly cracked tangent, which looked like a poor
      reference for the intact material carrying the load. MEASURED, it makes
      no difference at all: on fixed localized-crack fields spanning
      d = 0.5 .. 0.9999 (a 1e6 stiffness contrast) the two choices give
      identical iteration counts and identical stresses to every printed
      digit. It is kept only for the saved work per iteration, not for
      robustness.
    """
    if mechanics not in ("linear", "newton"):
        raise ValueError(
            f"unknown mechanics {mechanics!r}, expected 'linear' or 'newton'"
        )
    d_st = d_init
    H_st = H_init
    eps_bar_cur = None
    Nv = lam_vox.shape[0]
    control_nonzero = any(any(row) for row in control)
    control_arr = jnp.asarray(control, dtype=eps_bar.dtype)

    state_st = state_init
    iter_nr = None
    if eps_init is None:
        eps_prev = jnp.ones((3, 3, Nv)) * eps_bar[:, :, None]
        delta_st = None
        eps_bar_free_st = None
    else:
        # Same mean/fluctuation split the loop applies to each sweep's result
        # below. Only the stress-controlled part of the mean is kept: the
        # strain-controlled entries are this increment's eps_bar, not the
        # previous one's, and the Newton solver re-projects delta to zero
        # mean regardless.
        eps_prev = eps_init
        eps_bar_init = jnp.mean(eps_init, axis=-1)
        delta_st = eps_init - eps_bar_init[:, :, None]
        eps_bar_free_st = control_arr * eps_bar_init

    # One monitored stage per staggered sweep (shown at log level "sweep").
    # Eager path only: with early_exit=False this loop may be running under a
    # jit/vmap trace, where a wall clock and float() of the error mean nothing.
    mon = get_monitor() if early_exit else Monitor(level=None)

    # One increment = one fixed point, so the history must not carry across
    # increments: pairs from the previous applied strain extrapolate toward
    # the previous solution. d_init is the irreversibility floor -- an
    # extrapolated iterate is a linear combination with possibly negative
    # weights, so without the floor the accelerator can un-crack voxels.
    if accelerator is not None:
        # The accelerator clamps its own extrapolation, so it needs the same
        # ceiling -- otherwise it can step past d_cap and the cap below would
        # be doing the work of undoing it every sweep.
        accelerator.bounds = (0.0, float(d_cap))
        accelerator.reset(floor=np.asarray(d_init))

    nr_stall = 0
    nr_diverged = 0
    for iter_st in range(1, maxiter_st + 1):
        with mon.stage("sweep", iter_st) as sw:
            d_prev_st = d_st

            if mechanics == "newton":
                # state_on_failure="trial": a FAILED Newton by default returns
                # the increment-START plastic state (its contract for callers
                # that ignore the flag). The driving force below must not see
                # that: it would build psi+ and W_p from plastic flow that is
                # already gone from the strain. Converged sweeps then see this
                # increment's plastic work and failed ones do not, so H jumps
                # on every converged sweep. Measured on the 60^3 bi cell (eta
                # 0.25, eps_22 ~ 2.9%, Newton at a 1-3e-5 floor): a four-sweep
                # cycle -- Newton converges, err_abs jumps to 3-5e-3, three
                # failed sweeps settle it to 3e-4, repeat -- for 168 sweeps.
                # The state return-mapped at the returned strain instead makes
                # every sweep's driving force consistent with its own strain;
                # the solver has it already, so asking costs nothing.
                eps, sigma, state_new, converged_mech, iter_nr, res_nr = (
                    solve_displacement_based_nonlinear(
                        n, xi_flat, eps_bar, nl_local_update, state_init,
                        toler_lin=toler_lin, maxiter_lin=maxiter_cg,
                        toler_nr=toler_nr, maxiter_nr=maxiter_nr, C0=C0,
                        delta_init=delta_st, eps_bar_free_init=eps_bar_free_st,
                        control=control, stress_goal=stress_goal_arr,
                        line_search=line_search, return_residual=True,
                        linear_solver=linear_solver,
                        local_args=(d_st,), kernels=newton_kernels,
                        state_on_failure="trial",
                    )
                )
                # Recover what that solver does not return, for the next
                # iteration's warm start and for FractureSolution -- see above.
                eps_bar_cur = jnp.mean(eps, axis=-1)
                delta = eps - eps_bar_cur[:, :, None]
                delta_st = delta
                eps_bar_free_st = control_arr * eps_bar_cur
                state_st = state_new
            elif formulation == "lippmann_schwinger":
                _, C_eff = pff_local_update(eps_prev, d_st)
                if control_nonzero:
                    eps, sigma, delta, eps_bar_cur, converged_mech, _n_iter_outer = solve_lippmann_schwinger_mixed_bc(
                        n, C_eff, elastic_op, control, eps_bar, stress_goal_arr,
                        toler_lin=toler_lin, maxiter=maxiter_cg,
                    )
                else:
                    eps, sigma, delta, converged_mech = solve_lippmann_schwinger(
                        n, C_eff, elastic_op, eps_bar,
                        toler_lin=toler_lin, maxiter=maxiter_cg,
                    )
            elif formulation == "fourier_galerkin":
                _, C_eff = pff_local_update(eps_prev, d_st)
                eps, sigma, delta, eps_bar_cur, converged_mech = solve_fourier_galerkin(
                    n, C_eff, elastic_op, eps_bar, control, stress_goal_arr,
                    toler_lin=toler_lin, maxiter=maxiter_cg,
                )
            else:  # "displacement"
                _, C_eff = pff_local_update(eps_prev, d_st)
                eps, sigma, delta, eps_bar_cur, converged_mech = solve_displacement_based(
                    n, C_eff, xi_flat, eps_bar, control, stress_goal_arr,
                    toler_lin=toler_lin, maxiter=maxiter_cg,
                )
            eps_prev = eps

            if mechanics == "newton":
                # The driving force has to come from the materials here: psi+ is
                # built on the ELASTIC strain eps - eps_p (plastic strain stores no
                # energy), and it carries each phase's own beta_p*W_p term --
                # neither reconstructible from eps alone.
                drive, psi_pos = nl_driving_force(eps, state_st)
            else:
                drive, _ = strain_energy_amor_split(eps, lam_vox, mu_vox)
                psi_pos = drive
            if irreversibility == "increment":
                # History relative to the last ACCEPTED increment, not to the
                # previous sweep: a transient sweep (failed Newton, accelerator
                # overshoot) cannot ratchet H up permanently.
                H_st = update_history_hybrid(H_init, drive, d_init, d_thres=d_thres)
            else:
                H_st = update_history_hybrid(H_st, drive, d_prev_st, d_thres=d_thres)

            # Two different "previous damage" fields go into the damage solve,
            # and they must not be the same one:
            #
            # - d_n, the VISCOUS reference, is d_init. The term (eta/dt)*(d - d_n)
            #   only regularizes if d_n is the last converged increment. With the
            #   previous sweep there (as this loop used to pass) it vanishes at
            #   the staggered fixed point, so eta regularizes nothing: it merely
            #   under-relaxes each sweep, and an under-relaxed map with an
            #   eigenvalue above 1 still diverges. Measured on the 152^3 UD RVE
            #   (configs/simulation/fracture_uni_transverse_pp.yaml),
            #   t = 0.525 -> 0.625, where the original run hit staggered=40:
            #   plain Picard DIVERGES (residual 4.3e-2 -> 8.6e-2 over sweeps 3-7,
            #   total damage accelerating), so no accelerator or cutback can
            #   rescue it while eta is inert. With d_n = d_init and eta = 0.5
            #   (eta/dt = 5) the same increment converges in 5 sweeps, residual
            #   6.3e-2 -> 7.8e-4 at ~0.33 per sweep. See solve_fracture's eta note.
            #
            # - The irreversibility FLOOR stays the previous sweep, d_prev_st. A
            #   floor at d_init lets damage heal back within the increment
            #   wherever hybrid irreversibility leaves H unrestricted (d below
            #   d_thres), and on a localizing crack that oscillates instead of
            #   converging. Measured on
            #   test_materialmodels_phasefield_drucker_prager's seeded cube,
            #   eps_11 = 0.004: floor d_prev_st converges in 22 monotone sweeps;
            #   floor d_init overshoots to d_max 0.992, heals back, and is still
            #   cycling at 1-3e-2 after 30. The price of the per-sweep floor is
            #   that overshoot cannot be taken back, so a converged d satisfies
            #   d >= D(d) rather than d = D(d).
            #
            # At eta = 0 this is bit-for-bit the solve the loop always did; at the
            # eta = 1e-6 the configs so far use, the viscous change is below any
            # printed digit.
            floor = d_init if irreversibility == "increment" else d_prev_st
            if damage_bounds == "solve":
                # The bounds are part of the solve: the minimiser of the damage
                # subproblem over floor <= d <= d_cap (see solve_fracture's
                # damage_bounds), started from the current iterate.
                d_picard, converged_helm = solve_damage_helmholtz_bounded(
                    H_st, xi_flat, n, l0, Gc, d_init, floor, d_cap,
                    toler_cg=toler_helm, maxiter=maxiter_helm, eta=eta, dt=dt,
                    k=k_res_arr, x0=d_prev_st,
                )
            else:
                damage_solve = solve_damage_helmholtz_cg_het if Gc_heterogeneous else solve_damage_helmholtz_cg
                d_picard, converged_helm = damage_solve(
                    H_st, xi_flat, n, l0, Gc, d_init,
                    toler_cg=toler_helm, maxiter=maxiter_helm, eta=eta, dt=dt, k=k_res_arr,
                    d_floor=floor,
                )

                # Cap the damage BEFORE it becomes the iterate, so both the fixed
                # point and the accelerator see the capped map. d_cap < 1 leaves a
                # crack with g(d_cap) = (1 - d_cap)^2 + k_res residual stiffness
                # instead of k_res, which is what keeps the tangent from degenerating
                # -- see solve_fracture's docstring for the trade that makes.
                if d_cap < 1.0:
                    d_picard = jnp.minimum(d_picard, d_cap)

            # d_picard IS G(d_prev_st) -- one full sweep of the fixed point. The
            # accelerator recombines it with earlier sweeps (solvers.damage.
            # anderson); with none, d_st is d_picard and this path is bit-for-bit
            # the plain staggering it replaces.
            #
            # The accelerated iterate is floored at d_picard, i.e. it may add
            # damage on top of a Picard sweep but never take less. The
            # accelerator's own floor is d_init (reset above), and NGMRES
            # recombines with negative weights, so on its own it can take back
            # damage that an earlier sweep already locked in -- while every
            # Picard sweep after it re-floors at that lowered field. The two
            # floors disagree, and past the stress peak that is a cycle: on the
            # 60^3 mini RVEs (sim/sim/12_mini_eta, eta = 0.5) all three cases
            # stalled right after the peak, d_max going 0.975 -> 0.961 -> 0.975
            # and err_abs stuck at 2-6e-2 for 20-40 sweeps.
            # Flooring at d_prev_st instead is NOT enough: where the extrapolation
            # lies below d_prev_st but Picard wants to grow, max(cand, d_prev_st)
            # discards the Picard growth, and the loop stalled with an unchanged
            # residual for several sweeps. With d_picard (itself >= d_prev_st) as
            # the floor, every iterate makes at least Picard's progress and stays
            # <= d_cap, so it cannot cycle or stall; overshoot is permanent, the
            # same d >= D(d) price the Picard floor already pays.
            if accelerator is not None:
                cand = jnp.asarray(accelerator.step(d_prev_st, d_picard), dtype=d_picard.dtype)
                if irreversibility == "increment":
                    # The fixed point is d = D(d) within [d_init, d_cap], so the
                    # accelerated iterate only has to stay in that box (the
                    # accelerator already clamps to it); it may step BACK below
                    # the Picard iterate, which is what lets it damp the
                    # overshoot of a band-edge runaway instead of riding it.
                    d_st = jnp.clip(cand, d_init, d_cap)
                else:
                    d_st = jnp.maximum(cand, d_picard)
            else:
                d_st = d_picard

            # Convergence is measured on the PICARD residual ||G(d) - d||, not on
            # the accelerated step ||d_st - d_prev_st||. They are the same thing
            # without an accelerator, but an extrapolated step is deliberately
            # LARGER than the Picard one, so testing the step would make a
            # converging accelerated run look divergent and never terminate.
            diff = jnp.max(jnp.abs(d_picard - d_prev_st))
            if early_exit:
                # concrete Python float/bool -- fine outside vmap/jit (eager),
                # which is the only context solve_fracture is ever called in.
                err_abs = float(diff)
                err_rel = float(diff / (jnp.max(jnp.abs(d_st)) + 1e-30))
                staggered_converged = err_abs < toler_st_abs or err_rel < toler_st_rel
                if mon.enabled("sweep"):
                    # On the newton path, also the Newton count and residual --
                    # what separated a cycling cold-start Newton from a
                    # genuinely slow fixed point.
                    nr_note = ("" if mechanics != "newton" else
                               f"  nr={iter_nr}  r_nr={res_nr:.1e}")
                    sw.note(f"err_abs={err_abs:.3e}  d_max={float(jnp.max(d_st)):.4f}  "
                            f"mech={bool(converged_mech)}  helm={bool(converged_helm)}{nr_note}")
                # On the Newton path, a converged damage field is not enough to
                # stop: if this sweep's Newton failed, the fold below rejects the
                # increment, and the cutback that follows cannot help -- the miss
                # is a Newton accuracy floor in the cracked voxels, not a step
                # that is too large. Sweep again instead; Newton restarts warm
                # from its own last iterate and usually converges. Measured on the
                # 60^3 uni RVE (sim/sim/12_mini_eta, eta = 0.25, eps_22 ~ 5.9%):
                # sweeps went newton fail / ok / fail with err_abs 3e-4 on the
                # last, and the same pattern repeated at dt/2, so two attempts
                # (11 min) were thrown away on increments whose damage had
                # converged. Bounded by maxiter_st like any other sweep.
                if staggered_converged and (mechanics != "newton" or bool(converged_mech)):
                    break
                # ...but not indefinitely. Where Newton sits at an accuracy floor
                # just above toler_nr, re-sweeping a converged damage field never
                # ends: uni at eta 0.25, eps_22 ~ 7.5%, ran 90+ sweeps with
                # err_abs 1e-8..1e-6 and Newton 30/30 in every one (~3 h). After
                # NR_STALL_SWEEPS such sweeps in a row, stop and leave the verdict
                # to the fold below (rejected -> the stepper's cutback).
                nr_stall = nr_stall + 1 if staggered_converged else 0
                if nr_stall >= _NR_STALL_SWEEPS:
                    break
                # The stall guard above only fires once the damage has converged.
                # A DIVERGED Newton never gets there: each sweep warm-starts from
                # the previous failed iterate, so the failure is absorbing and the
                # loop runs to maxiter_st on damage driven by non-equilibrium
                # strain. Tangled 152^3 PP RVE (fracture_tangled_pp.yaml), t =
                # 0.25 -> 0.29: Newton converged in sweeps 1-3, then failed 30/30
                # from sweep 4 on with r = 0.5, 3, 9, ... 38, at ~20 min a sweep --
                # 80+ sweeps (26 h) with maxiter_st 200 still ~40 h from the first
                # cutback. r is ||residual|| / ||sigma||, so r > 1 is divergence,
                # not a near miss: across every sweep log in sim/sim/12_mini_eta,
                # 01_uni and 11_mini_square, no attempt with a Newton failure above
                # r = 0.24 was ever accepted. Near-miss failures (bi cell, r ~ 0.2,
                # which did recover after 12 sweeps) are left to the guard above.
                nr_diverged = (nr_diverged + 1
                               if mechanics == "newton" and not bool(converged_mech)
                               and res_nr > _NR_DIVERGED_RES else 0)
                if nr_diverged >= _NR_DIVERGED_SWEEPS:
                    mon.log("sweep", f"Newton diverged in {nr_diverged} consecutive "
                                     f"sweeps -- giving up on the increment")
                    break
            else:
                # stay array-valued -- float()/bool() on a batched/traced value
                # would raise under vmap; every batch lane must run the same
                # (here: all maxiter_st) iterations regardless of its own
                # convergence, so there's nothing to break out of anyway.
                err_abs = diff
                err_rel = diff / (jnp.max(jnp.abs(d_st)) + 1e-30)
                staggered_converged = jnp.logical_or(err_abs < toler_st_abs, err_rel < toler_st_rel)

    eps_p_out, alpha_out, W_p_out = (
        state_st if mechanics == "newton" else (None, None, None))
    if mechanics == "newton":
        # Fold the mechanical result into the increment's own convergence, so
        # solve_automatic's cutback can actually see it. FractureSolution.
        # converged returns converged_staggered alone, which is defensible on
        # the linear path (a failed CG there is rare and its damage update is
        # still a contraction) but not here: a failed Newton sub-solve returns
        # a non-equilibrium state -- observed as a small NEGATIVE macroscopic
        # stress under applied tension. Without this, the stepper accepts
        # that increment and carries the bad plastic state forward. The
        # failures behind that observation were cold Newton starts, which
        # eps_init removes (see solve_fracture), but Newton can still fail on
        # too large a step, so the fold stays.
        #
        # Only the newton path is changed; the linear path's reporting is left
        # exactly as it was.
        if early_exit:
            staggered_converged = bool(staggered_converged) and bool(converged_mech)
        else:
            staggered_converged = jnp.logical_and(
                staggered_converged, jnp.asarray(converged_mech))
    return FractureSolution(
        eps=eps, sigma=sigma, delta=delta, d=d_st, H=H_st, psi_pos=psi_pos,
        converged_mech=converged_mech, converged_helm=converged_helm,
        converged_staggered=staggered_converged,
        iter_staggered=iter_st, err_abs=err_abs, err_rel=err_rel,
        eps_bar=eps_bar_cur,
        eps_p=eps_p_out, alpha=alpha_out, W_p=W_p_out, iter_nr=iter_nr,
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
) -> FractureSolution:
    """
    vmap/jit-safe counterpart to solve_fracture: identical physics and
    parameters, but the staggered loop always runs exactly maxiter_st
    iterations -- no early break on convergence -- so every batch lane
    under jax.vmap takes the same, data-independent control flow (no
    per-lane Python bool()/float() concretization either). Trades some
    wasted staggered iterations (every increment always runs to
    maxiter_st) for actually being traceable/batchable.

    Convergence is NOT enforced or checked here -- inspect the returned
    FractureSolution's .converged_staggered/.converged_mech/.converged_helm
    yourself (per batch lane, after leaving vmap) instead of relying on a
    driver to raise for you.

    See solve_fracture's docstring for every parameter's meaning; unlike it,
    there's no early-exit path, so there's nothing else different here.
    """
    if formulation not in ("lippmann_schwinger", "displacement", "fourier_galerkin"):
        raise ValueError(
            f"unknown formulation {formulation!r}, expected 'lippmann_schwinger', "
            f"'displacement', or 'fourier_galerkin'"
        )
    # No stateful phase-field material here, and this is not a limitation that
    # can be worked around at this level: the nonlinear mechanical sub-solve
    # such a material needs is solve_displacement_based_nonlinear, which
    # concretizes its Newton residual to a Python float, so the path cannot be
    # traced -- and being traceable under jax.vmap is the only reason these
    # _fixed entry points exist. solve_fracture_incremental_fixed reaches this
    # check through here too.
    if _has_plastic_pff(materials):
        raise ValueError(
            "solve_fracture_fixed cannot take a stateful phase-field material "
            "(PhaseFieldDruckerPrager): its mechanical sub-solve is a Newton "
            "iteration whose residual is concretized to a Python float, so it "
            "cannot run under jax.jit or jax.vmap. Use solve_fracture or "
            "solve_fracture_incremental instead -- eager, with early exit and "
            "load-step cutback"
        )

    control = control if control is not None else _ZERO_CONTROL
    stress_goal_arr = jnp.zeros((3, 3)) if stress_goal is None else stress_goal

    pff_local_update = assemble_pff_local_update(materials, phase)
    lam_vox, mu_vox = lame_field(materials, phase)
    xi_flat = build_freq_grid(n, L)
    k_res_arr = k_res_field(materials, phase) if k_res is None else k_res

    # Gc_heterogeneous is decided WITHOUT inspecting any array derived from
    # `phase` (float()/bool() on a value that traces back to `phase` breaks
    # under jax.vmap, since `phase` is exactly the argument a caller batches
    # different RVE realizations over). Gc=None gathers per-material -- its
    # heterogeneity is a static property of `materials` (plain Python floats),
    # not something to inspect on the resulting per-voxel field. An explicit
    # array Gc is trusted at face value (no auto-collapse-if-uniform check,
    # unlike solve_fracture) -- pass a scalar yourself if you know it's
    # uniform and want the cheaper homogeneous solver.
    if Gc is None:
        Gc = Gc_field(materials, phase)
        Gc_values = {float(m.Gc) for m in materials if m.Gc is not None}
        Gc_heterogeneous = len(Gc_values) > 1
    else:
        Gc_heterogeneous = isinstance(Gc, jnp.ndarray) and jnp.ndim(Gc) > 0

    if formulation == "lippmann_schwinger":
        elastic_op = build_reference_green_operator(n, L, materials, scheme=scheme)
    elif formulation == "fourier_galerkin":
        elastic_op = build_galerkin_projector(n, L, scheme=scheme)
    else:
        elastic_op = None

    return _staggered_loop(
        n=n, l0=l0, formulation=formulation, control=control, stress_goal_arr=stress_goal_arr,
        pff_local_update=pff_local_update, lam_vox=lam_vox, mu_vox=mu_vox, xi_flat=xi_flat, k_res_arr=k_res_arr,
        Gc=Gc, Gc_heterogeneous=Gc_heterogeneous, elastic_op=elastic_op,
        eps_bar=eps_bar, d_init=d_init, H_init=H_init,
        toler_lin=toler_lin, maxiter_cg=maxiter_cg,
        toler_helm=toler_helm, maxiter_helm=maxiter_helm,
        eta=eta, dt=dt, d_thres=d_thres,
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
) -> list[FractureSolution]:
    """
    vmap/jit-safe counterpart to solve_fracture_incremental(stepping="fixed"),
    built on solve_fracture_fixed instead of solve_fracture -- so both the
    staggered loop AND the load-stepping loop are free of data-dependent
    Python control flow (no bool()/float() on a convergence value, no break,
    no cutback, no raise-on-non-convergence). ``n_steps = round(1/dt_step)``
    is a static Python int, identical for every batch lane, so the whole
    thing unrolls to one fixed, uniform computation graph -- this is the
    function to jax.vmap over multiple RVE realizations (batch ``phase``,
    keep n/L/materials/eps_bar/... shared via in_axes=None), e.g. to sample
    several random-seed realizations at the same fibre volume fraction.

    Convergence is never checked or enforced -- unlike solve_fixed, this
    NEVER raises; a non-converged increment just keeps going with whatever
    (possibly still-transient) d/H it produced. Inspect each returned
    FractureSolution's .converged_staggered yourself, per batch lane, after
    leaving vmap.

    Returns list[FractureSolution], one per fixed step -- NOT
    list[IncrementResult] like solve_fracture_incremental: there's no
    wall-clock/writer/on_increment bookkeeping here, none of which make
    sense once this runs inside a jax.vmap batch. See solve_fracture's
    docstring for every other parameter's meaning.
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
    toler_nr:     float = 1e-8,
    maxiter_nr:   int = 50,
    line_search:  int = 0,
    linear_solver: str = "cg",
    damage_bounds: str = "clip",
    irreversibility: str = "sweep",
    write_plastic_strain_tensor: bool = False,
    accelerator:  str | object | None = None,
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
    writer:       IncrementalWriter | None = None,
    orientation:  jnp.ndarray | None = None,
    on_increment: Callable[[IncrementResult, float], None] | None = None,
    state_init:   tuple | None = None,
    eps_init:     jnp.ndarray | None = None,
    t_start:      float = 0.0,
    first_step:   int = 1,
    write_checkpoint: bool = False,
    factor_dec_exhausted: float | None = None,
    hold_until_passed: bool = False,
    keep_solutions: bool = True,
) -> list[IncrementResult]:
    """
    solve_fracture, load-stepped up to the target eps_bar (Abaqus-*STATIC
    style) via problems.incremental -- same pattern as
    problems.mechanics.solve_mechanics, with one addition: the
    damage/history state (d, H) is path-dependent, so it must be threaded
    from one accepted increment to the next rather than recomputed per call.

    That threading is done via a plain mutable closure over ``_state``,
    updated *only* inside ``on_increment`` -- which problems.incremental
    already guarantees fires exactly once per *accepted* increment, never
    on a rejected cutback attempt (see solve_automatic's docstring). This
    means solve_fn itself must stay read-only with respect to ``_state``:
    solve_automatic may call solve_fn several times per increment (one per
    cutback attempt) before accepting one, all of which must start from the
    same last-accepted (d, H), not from whatever a previous, rejected,
    too-large-dt attempt produced.

    ``dt_step`` is the load-stepping *target* increment size (problems.
    incremental's ``dt`` argument to solve_fixed) -- named differently here
    because solve_fracture's own ``dt`` parameter means something else (the
    damage equation's viscous-regularisation timestep). This function does
    not take that ``dt`` directly: it derives the *actual* per-increment
    value itself, as ``t - t_prev`` (the real gap between this increment's
    cumulative load fraction and the last *accepted* one), and passes that
    to solve_fracture. This matters because the real step size isn't always
    dt_step -- solve_fixed's last step can be shorter, and solve_automatic's
    varies every increment by construction -- so a fixed viscosity timestep
    would silently apply the wrong eta/dt strength on any increment whose
    real size differs from whatever value happened to be passed in.
    ``t_prev`` is tracked the same read-in-solve_fn/write-in-on_increment
    way as ``d``/``H``, for the same cutback-safety reason.

    ``stepping``, ``writer``, ``orientation``, ``on_increment`` -- see
    problems.mechanics.solve_mechanics's docstring; the only difference is
    the extra "damage" field written per increment here.
    All other parameters are solve_fracture's own.

    ``factor_dec_exhausted``, ``hold_until_passed`` (stepping="automatic"
    only) are problems.incremental.solve_automatic's rules for attempts that
    run out of their budget, with an attempt's effort = its staggered sweeps
    / ``maxiter_st``: a larger cut after an attempt that ran out of sweeps,
    and no growth back into a load that was just rejected. Both off by
    default. They limit the damage when ``maxiter_st`` is hit; they do not
    replace a ``maxiter_st`` large enough for a crack that runs at fixed
    strain (FINDINGS.md F30-F32).

    ``keep_solutions=False`` (stepping="fixed" or "automatic") keeps only
    the last increment's solution in the returned list; the earlier ones are
    dropped as the run goes (problems.incremental.solve_automatic). Use it
    with ``writer``: on a large grid the solutions of a whole run do not fit
    on the device.

    Checkpoint / restart
    --------------------
    ``write_checkpoint`` (needs ``writer``) adds what the written output
    lacks for a restart: the history field ``history`` (H) and the plastic
    strain tensor ``eps_p`` (Voigt, as write_plastic_strain_tensor writes
    it), plus the increment's step size as the group attribute ``dt`` next
    to ``time``. With the fields always written (damage, strain, strain_p =
    alpha, plastic_work = W_p) that is the whole state carried from one
    accepted increment to the next; utils.io.reader.read_fracture_checkpoint
    reads it back in the solver layout.

    A restart from increment k passes that state in: ``d_init``/``H_init``,
    ``state_init`` = (eps_p, alpha, W_p) (plastic materials; None starts
    from the virgin state), ``eps_init`` (the first sweep's strain, see
    solve_fracture -- None starts from the uniform eps_bar, as a fresh run
    does), ``t_start`` = its load fraction and ``first_step`` = k + 1 (the
    numbering continues). Increment k + 1 then reproduces the original run's
    to round-off provided the step is the same: ``dt_init = min(dt_k *
    factor_inc, dt_max)`` with dt_k the checkpoint's ``dt``, the step the
    original tried next (see problems.incremental.solve_automatic). Nothing
    else is carried across increments -- the accelerator is reset per
    increment. A restart needs stepping="automatic": "fixed" and "single" lay
    their increments out from t = 0.

    Returns
    -------
    list[IncrementResult] -- .solution is a FractureSolution per increment.
    """
    # ``state`` (the plastic state, only for a stateful phase-field material)
    # is threaded here exactly like d/H/t_prev, and for the same reason: it is
    # path-dependent, and solve_automatic may call solve_fn several times per
    # increment before accepting one. Writing it ONLY in _on_increment -- which
    # problems.incremental guarantees fires once per ACCEPTED increment -- is
    # what keeps a rejected cutback attempt from advancing plastic flow.
    if (t_start != 0.0 or first_step != 1) and stepping != "automatic":
        raise ValueError(
            f"a restart (t_start={t_start}, first_step={first_step}) needs "
            f"stepping='automatic', got {stepping!r} -- 'fixed' and 'single' lay "
            "their increments out from t = 0"
        )
    if write_checkpoint and writer is None:
        raise ValueError("write_checkpoint=True needs a writer to write the checkpoint to")
    # One accelerator instance for the whole run, reset per increment inside
    # _staggered_loop (the fixed point moves with the applied strain). Built
    # from a name so a YAML config can select it; an already-built instance is
    # passed through untouched.
    if accelerator is None or isinstance(accelerator, str):
        kw = {"depth": accel_depth}
        if accelerator is not None and str(accelerator).lower() == "anderson":
            kw["beta"] = accel_beta
        accel = build_accelerator(accelerator, **kw)
    else:
        accel = accelerator
    if accel is not None:
        print(f"Solver : staggered accelerator = {accel!r}")

    # ``eps`` is the last accepted increment's strain, the first sweep's
    # starting point in solve_fracture (eps_init) -- threaded the same way as
    # d/H, so a cutback retry restarts from the accepted strain and never from
    # a rejected attempt's. A restart seeds all of it from the checkpoint (see
    # the docstring); a fresh run starts from None for both.
    _state = {
        "d": d_init, "H": H_init, "t_prev": float(t_start),
        "plastic": None if state_init is None else tuple(jnp.asarray(a) for a in state_init),
        "eps": None if eps_init is None else jnp.asarray(eps_init),
    }

    # Per-run preparation, once: material callables, fields, operators, and
    # the compiled mechanical solve every sweep of every increment then
    # reuses (see prepare_fracture).
    setup = prepare_fracture(
        n, L, phase, materials, Gc=Gc, k_res=k_res, formulation=formulation,
        scheme=scheme, control=control, maxiter_cg=maxiter_cg,
        linear_solver=linear_solver)

    def solve_fn(t: float) -> FractureSolution:
        dt_actual = t - _state["t_prev"]
        sol = solve_fracture(
            n, L, phase, materials, t * eps_bar, l0, Gc, setup=setup,
            d_init=_state["d"], H_init=_state["H"],
            formulation=formulation, scheme=scheme, control=control, stress_goal=stress_goal,
            toler_lin=toler_lin, maxiter_cg=maxiter_cg,
            toler_helm=toler_helm, maxiter_helm=maxiter_helm,
            eta=eta, dt=dt_actual, d_thres=d_thres, k_res=k_res,
            toler_st_abs=toler_st_abs, toler_st_rel=toler_st_rel, maxiter_st=maxiter_st,
            state_init=_state["plastic"], toler_nr=toler_nr, maxiter_nr=maxiter_nr,
            line_search=line_search, linear_solver=linear_solver,
            damage_bounds=damage_bounds, irreversibility=irreversibility,
            accelerator=accel, d_cap=d_cap, eps_init=_state["eps"],
        )
        # Per-attempt fields for the monitor's "solve" line (problems.
        # incremental opens one per cutback attempt and adds the clock and
        # elapsed time): a rejected attempt's cost and state are otherwise
        # invisible, since on_increment fires only on the accepted one.
        mon = get_monitor()
        if mon.enabled("solve"):
            acc_note = ("" if accel is None else
                        f"  accel={accel.n_accelerated}/{accel.n_steps}"
                        f"  rej={accel.n_rejected}")
            mon.note(f"staggered={sol.iter_staggered}  mech={bool(sol.converged_mech)}  "
                     f"d_max={float(jnp.max(sol.d)):.4f}  err_abs={float(sol.err_abs):.3e}"
                     f"{acc_note}", kind="solve")
        return sol

    def _on_increment(result: IncrementResult) -> None:
        sol = cast(FractureSolution, result.solution)
        _state["d"] = sol.d
        _state["H"] = sol.H
        _state["t_prev"] = result.t
        _state["eps"] = sol.eps
        if sol.eps_p is not None:
            _state["plastic"] = (sol.eps_p, sol.alpha, sol.W_p)

        write_time = 0.0
        if writer is not None:
            with get_monitor().stage("write") as st_write:
                eps_grid   = field_to_grid(sol.eps, n)
                sigma_grid = field_to_grid(sol.sigma, n)
                sigma_vm   = von_mises(sigma_grid)
                eps_bar_u  = sol.eps_bar if sol.eps_bar is not None else result.t * eps_bar
                u_grid     = compute_displacement(sol.eps, eps_bar_u, n, L)
                fields = {
                    "phase":        np.asarray(phase).reshape(n).astype(np.float32),
                    "strain":       to_voigt(eps_grid).astype(np.float64),
                    "stress":       to_voigt(sigma_grid).astype(np.float64),
                    "von_mises":    sigma_vm.astype(np.float64),
                    "displacement": u_grid.astype(np.float64),
                    "damage":       np.asarray(sol.d).reshape(n).astype(np.float64),
                    "strain_energy_pos": np.asarray(sol.psi_pos).reshape(n).astype(np.float64),
                }
                # The checkpoint: with damage, strain and the plastic fields
                # below, the whole state _state carries to the next increment
                # (see the docstring). float64, so the round trip is exact.
                if write_checkpoint:
                    fields["history"] = np.asarray(sol.H).reshape(n).astype(np.float64)
                # Plastic output, only when a stateful phase-field material made
                # the run plastic at all. Field names match
                # scripts/simulation/solve_inelastic.py's ("strain_p" = alpha, the
                # eps_p tensor behind the same opt-in) so
                # scripts/postprocessing/homogenize.py picks them up unchanged.
                if sol.alpha is not None:
                    fields["strain_p"] = np.asarray(sol.alpha).reshape(n).astype(np.float64)
                    fields["plastic_work"] = np.asarray(sol.W_p).reshape(n).astype(np.float64)
                    if write_plastic_strain_tensor or write_checkpoint:
                        fields["eps_p"] = to_voigt(
                            field_to_grid(sol.eps_p, n)).astype(np.float64)
                if orientation is not None:
                    fields["orientation"] = np.asarray(orientation).T.reshape(*n, 3).astype(np.float64)
                writer.write_increment(result.step, fields, time=result.t,
                                       attrs={"dt": result.dt} if write_checkpoint else None)
            write_time = st_write.elapsed
        if on_increment is not None:
            on_increment(result, write_time)

    if stepping == "single":
        return solve_path(solve_fn, [1.0], on_increment=_on_increment)
    elif stepping == "fixed":
        if dt_step is None:
            raise ValueError("stepping='fixed' requires dt_step")
        return solve_fixed(solve_fn, dt_step, on_increment=_on_increment,
                           keep_solutions=keep_solutions)
    elif stepping == "automatic":
        return solve_automatic(
            solve_fn, dt_init=dt_init, dt_min=dt_min, dt_max=dt_max,
            factor_inc=factor_inc, factor_dec=factor_dec,
            max_cutbacks=max_cutbacks, max_steps=max_steps,
            on_increment=_on_increment, t_start=t_start, first_step=first_step,
            effort=lambda sol: int(sol.iter_staggered) / maxiter_st,
            factor_dec_exhausted=factor_dec_exhausted,
            hold_until_passed=hold_until_passed,
            keep_solutions=keep_solutions,
        )
    else:
        raise ValueError(
            f"unknown stepping {stepping!r}, expected 'single', 'fixed', or 'automatic'"
        )
