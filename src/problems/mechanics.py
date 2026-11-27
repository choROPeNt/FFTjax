"""
Mechanical (elasticity) problem: build C(x), pick a formulation, solve.

``solve_mechanics`` is the entry point (single or load-stepped, always a list
of IncrementResult whose ``.solution`` is a ``MechanicsIncrement``).
``solve_displacement_based_nonlinear`` is the Newton-CG driver for nonlinear
local laws (e.g. plasticity, one ``InelasticIncrement`` per load point); it
takes the caller's ``local_update`` instead of assembling materials.
"""

import utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

from functools import partial
from typing import Any, Callable, NamedTuple, Sequence, Tuple
from math import prod

from jax import jit
import jax.numpy as jnp
import numpy as np

from materialmodels.assembly import assemble_C_field
from operators.fft_distributed import distributed_fft_flat, distributed_ifft_flat
from operators.galerkin import build_galerkin_projector
from operators.green import build_freq_grid, build_reference_green_operator, nyquist_safe_xi
from post.fields import homogenize, macroscopic_response, mechanical_fields
from problems.incremental import IncrementResult, Observer, solve_stepping
from solvers.elliptic.base import EllipticSolver
from solvers.elliptic.vector.displacement_based import DisplacementBasedSolver
from solvers.elliptic.vector.fourier_galerkin import FourierGalerkinSolver
from solvers.elliptic.vector.lippmann_schwinger import LippmannSchwingerSolver
from solvers.elliptic.vector.mixed_bc import (
    _ZERO_CONTROL, _active_pairs, macro_block_preconditioner, sv2sm as _sv2sm, sm2sv as _sm2sv,
)
from jax.scipy.sparse.linalg import gmres as _jax_gmres
from solvers.krylov.cg import cg_solve, cg_solve_best
from solvers.types import EllipticSolution, SolveStatus
from utils.monitor import format_status, get_monitor

FORMULATIONS = ("lippmann_schwinger", "displacement", "fourier_galerkin")


class MechanicsIncrement(NamedTuple):
    """One elasticity increment: an ``EllipticSolution`` under mechanics names."""

    solution: EllipticSolution

    @property
    def eps(self) -> jnp.ndarray:
        """(3, 3, Nv) strain."""
        return self.solution.grad

    @property
    def sigma(self) -> jnp.ndarray:
        """(3, 3, Nv) stress."""
        return self.solution.flux

    @property
    def delta(self) -> jnp.ndarray:
        """(3, 3, Nv) strain correction from the CG solve."""
        return self.solution.delta

    @property
    def eps_bar(self) -> jnp.ndarray:
        """(3, 3) macroscopic strain, stress-controlled entries solved."""
        return self.solution.grad_bar

    @property
    def converged(self) -> jnp.ndarray:
        return self.solution.converged

    def statuses(self) -> dict[str, SolveStatus]:
        return {"cg": self.solution.status}

    def macroscopic(self) -> dict[str, Any]:
        """Homogenized response (``post.fields.macroscopic_response``)."""
        return macroscopic_response(*homogenize(self.eps, self.sigma))

    def fields(self, n: Tuple[int, ...], L: Tuple[float, ...]) -> dict[str, np.ndarray]:
        """Strain, stress, von Mises and displacement grids for the writer."""
        return mechanical_fields(self.eps, self.sigma, self.eps_bar, n, L)


class InelasticIncrement(NamedTuple):
    """
    One Newton solve of a stateful (plastic) material at one load point.

    Attributes
    ----------
    eps, sigma : (3, 3, Nv) strain and stress
    eps_p      : (3, 3, Nv) plastic strain, ``state[0]``
    eps_bar    : (3, 3) macroscopic strain reached (stress-controlled entries solved)
    state      : material state ``(eps_p, alpha)``; on non-convergence the
                 last converged one (see solve_displacement_based_nonlinear)
    converged  : Newton converged within maxiter_nr
    n_iter     : Newton iterations run
    residual   : relative Newton residual of the returned strain (NaN if not given)
    """

    eps:       jnp.ndarray
    sigma:     jnp.ndarray
    eps_p:     jnp.ndarray
    eps_bar:   jnp.ndarray
    state:     tuple
    converged: bool
    n_iter:    int
    residual:  float = float("nan")

    def statuses(self) -> dict[str, SolveStatus]:
        return {"newton": SolveStatus(self.converged, self.n_iter, self.residual)}

    def macroscopic(self) -> dict[str, Any]:
        """Homogenized response (``post.fields.macroscopic_response``)."""
        return macroscopic_response(*homogenize(self.eps, self.sigma))

    def fields(self, n: Tuple[int, ...], L: Tuple[float, ...]) -> dict[str, np.ndarray]:
        """``MechanicsIncrement.fields`` plus the accumulated plastic strain ``strain_p``."""
        fields = mechanical_fields(self.eps, self.sigma, self.eps_bar, n, L)
        fields["strain_p"] = np.asarray(self.state[1]).reshape(n).astype(np.float64)
        return fields


def elastic_solver_from_op(
    formulation: str,
    n:           Tuple[int, ...],
    op:          Any,
    xi_flat:     jnp.ndarray,
    control:     Tuple[Tuple[int, ...], ...] = _ZERO_CONTROL,
    toler_lin:   float = 1e-6,
    maxiter:     int = 1000,
    n_devices:   int | None = None,
) -> EllipticSolver:
    """
    The ``EllipticSolver`` of a formulation around an operator built once:
    the reference Green operator (lippmann_schwinger) or Galerkin projector
    (fourier_galerkin); displacement needs only ``xi_flat``.
    """
    if formulation == "lippmann_schwinger":
        return LippmannSchwingerSolver(n, op, control, toler_lin, maxiter, n_devices=n_devices)
    if formulation == "displacement":
        return DisplacementBasedSolver(n, xi_flat, control, toler_lin, maxiter, n_devices=n_devices)
    if formulation == "fourier_galerkin":
        return FourierGalerkinSolver(n, op, control, toler_lin, maxiter, n_devices=n_devices)
    raise ValueError(f"unknown formulation {formulation!r}, expected one of {FORMULATIONS}")


def build_elastic_solver(
    formulation: str,
    n:           Tuple[int, ...],
    L:           Tuple[float, ...],
    materials:   list,
    scheme:      str = "rotated",
    control:     Tuple[Tuple[int, ...], ...] = _ZERO_CONTROL,
    toler_lin:   float = 1e-6,
    maxiter:     int = 1000,
    n_devices:   int | None = None,
) -> EllipticSolver:
    """The ``EllipticSolver`` of a formulation; parameters as ``solve_mechanics``."""
    if formulation == "lippmann_schwinger":
        op = build_reference_green_operator(n, L, materials, scheme=scheme, n_devices=n_devices)
    elif formulation == "fourier_galerkin":
        op = build_galerkin_projector(n, L, scheme=scheme, n_devices=n_devices)
    else:
        op = None
    xi_flat = build_freq_grid(n, L) if formulation == "displacement" else None
    return elastic_solver_from_op(formulation, n, op, xi_flat, control, toler_lin, maxiter, n_devices)


def _solve_mechanics_step(
    n:           Tuple[int, ...],
    L:           Tuple[float, ...],
    phase:       jnp.ndarray,
    materials:   list,
    eps_bar:     jnp.ndarray,
    formulation: str = "lippmann_schwinger",
    scheme:      str = "rotated",
    control:     Tuple[Tuple[int, ...], ...] = _ZERO_CONTROL,
    stress_goal: jnp.ndarray | None = None,
    toler_lin:   float = 1e-6,
    maxiter:     int = 1000,
    n_devices:   int | None = None,
) -> MechanicsIncrement:
    """One solve at a fixed macroscopic strain; parameters as ``solve_mechanics``."""
    solver = build_elastic_solver(formulation, n, L, materials, scheme, control,
                                  toler_lin, maxiter, n_devices)
    C_field = assemble_C_field(materials, phase, n=n, n_devices=n_devices)
    return MechanicsIncrement(solver.solve(C_field, eps_bar, stress_goal))


def solve_mechanics(
    n:            Tuple[int, ...],
    L:            Tuple[float, ...],
    phase:        jnp.ndarray,
    materials:    list,
    eps_bar:      jnp.ndarray,
    stepping:     str = "single",
    formulation:  str = "lippmann_schwinger",
    scheme:       str = "rotated",
    control:      Tuple[Tuple[int, ...], ...] | None = None,
    stress_goal:  jnp.ndarray | None = None,
    toler_lin:    float = 1e-6,
    maxiter:      int = 1000,
    n_devices:    int | None = None,
    dt:           float | None = None,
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
    Mechanical equilibrium on a phase-labelled periodic grid under a
    macroscopic strain, optionally with mixed strain/stress control and load stepping.

    Parameters
    ----------
    n, L        : grid shape and domain size
    phase       : (Nv,) int phase index
    materials   : material per phase
    eps_bar     : (3, 3) macroscopic strain at t = 1; stress-controlled entries ignored
    stepping    : "single" (one solve), "fixed" (increments of ``dt``) or
                  "automatic" (adaptive with cutbacks, see problems.incremental)
    formulation : "lippmann_schwinger" (reference medium; mixed BC by outer
                  correction), "displacement" (true tangent, bordered CG) or
                  "fourier_galerkin" (no reference medium, DC-identity mixed BC)
    scheme      : "standard" or "rotated" (lippmann_schwinger, fourier_galerkin)
    control     : (3, 3) 0/1 mask, 1 = stress-controlled (None = pure strain)
    stress_goal : (3, 3) macroscopic target stress, stress-controlled entries only (None = 0)
    toler_lin, maxiter : CG tolerance and iteration cap
    n_devices   : device cap for domain decomposition (None = all)
    dt, dt_init, dt_min, dt_max, factor_inc, factor_dec, max_cutbacks, max_steps :
                  load-stepping controls (``dt`` required for "fixed")
    observers   : per-increment observers (IncrementalWriter, Monitor,
                  StatsTable, callables), see problems.incremental

    Returns
    -------
    list[IncrementResult], one per increment; ``.solution`` is a MechanicsIncrement
    """
    control = control if control is not None else _ZERO_CONTROL

    def solve_fn(t: float) -> MechanicsIncrement:
        return _solve_mechanics_step(
            n, L, phase, materials, t * eps_bar,
            formulation=formulation, scheme=scheme, control=control,
            stress_goal=stress_goal, toler_lin=toler_lin, maxiter=maxiter,
            n_devices=n_devices,
        )

    return solve_stepping(
        solve_fn, stepping, observers, dt=dt,
        dt_init=dt_init, dt_min=dt_min, dt_max=dt_max, factor_inc=factor_inc,
        factor_dec=factor_dec, max_cutbacks=max_cutbacks, max_steps=max_steps,
    )


_LINEAR_SOLVERS = ("cg", "cg_best", "gmres")


class NewtonKernels:
    """
    The compiled pieces of solve_displacement_based_nonlinear, built once by
    ``build_newton_kernels`` and reused: they close over ``local_update`` and
    static configuration only, everything else is an argument. Rebuilding them
    per solve recompiled every staggered sweep (3.5-22 s, 44-83% of a sweep at
    24^3; FINDINGS.md F20).
    """

    __slots__ = ("local_update", "config", "zero_mean", "residual", "correction",
                 "linear_system")

    def __init__(self, local_update, config, zero_mean, residual, correction, linear_system):
        self.local_update = local_update
        self.config = config
        self.zero_mean = zero_mean
        self.residual = residual
        self.correction = correction
        self.linear_system = linear_system     # not jitted: (C_tan, iq, C0) -> (A_op, M)

    def check(self, local_update, config) -> None:
        """Raise if these kernels were built for a different problem than the
        call that is about to use them."""
        if local_update is not self.local_update:
            raise ValueError(
                "kernels were built for a different local_update callable than "
                "the one passed to this solve")
        if config != self.config:
            names = ("n", "control", "maxiter_lin", "n_devices", "linear_solver")
            diff = [f"{k}: built with {a!r}, called with {b!r}"
                    for k, a, b in zip(names, self.config, config) if a != b]
            raise ValueError("kernels do not match this solve -- " + "; ".join(diff))


def _kernel_config(n, control, maxiter_lin, n_devices, linear_solver):
    return (tuple(int(v) for v in n), tuple(tuple(int(c) for c in row) for row in control),
            int(maxiter_lin), n_devices, linear_solver)


def build_newton_kernels(
    n:             Tuple[int, ...],
    local_update:  Callable[..., Tuple[jnp.ndarray, jnp.ndarray, Any]],
    control:       Tuple[Tuple[int, ...], ...] | None = None,
    maxiter_lin:   int = 1000,
    n_devices:     int | None = None,
    linear_solver: str = "cg",
) -> NewtonKernels:
    """
    Compile the residual and the linearized correction of
    solve_displacement_based_nonlinear for one constitutive callable, grid and
    control mask; pass the result as its ``kernels``. ``local_update(eps,
    state, *local_args)`` must be pure: whatever it closes over is baked in at
    the first call, so a per-call field (damage) goes through ``local_args``.
    Parameters as solve_displacement_based_nonlinear (checked there).
    """
    if linear_solver not in _LINEAR_SOLVERS:
        raise ValueError(
            f"linear_solver must be one of {_LINEAR_SOLVERS}, got {linear_solver!r}")
    control = control if control is not None else _ZERO_CONTROL
    config = _kernel_config(n, control, maxiter_lin, n_devices, linear_solver)
    n = config[0]
    Nv = prod(n)
    pairs = _active_pairs(control)

    def fft_(x):
        return distributed_fft_flat(x, n, n_devices=n_devices)

    def ifft_(x):
        return distributed_ifft_flat(x, n, n_devices=n_devices)

    # ── mixed-BC bookkeeping, same convention as solve_displacement_based
    #    (shared implementation, see solvers.elliptic.vector.mixed_bc) --
    #    pairs=() (pure strain) makes every one of these a no-op.
    sv2sm = partial(_sv2sm, pairs=pairs)
    sm2sv = partial(_sm2sv, pairs=pairs)

    def unpack(x_flat):
        du = x_flat[: 3 * Nv].reshape(3, Nv)
        sv = x_flat[3 * Nv:]
        return du, sv

    def pack(du, sv):
        return jnp.concatenate([du.reshape(-1), sv])

    def strain_from_correction(dU, iq):
        """
        Zero-mean strain of a displacement-like unknown: delta's update from a
        Newton correction; the macro update (mixed BC) goes to eps_bar_free.
        """
        dU_hat   = fft_(dU)
        grad_hat = jnp.einsum("im,jm->ijm", dU_hat, iq)
        eps_hat  = 0.5 * (grad_hat + jnp.transpose(grad_hat, (1, 0, 2)))
        eps_hat  = eps_hat.at[:, :, 0].set(0.0)
        return ifft_(eps_hat)

    def strain_from_u(du, deps_bar_free, iq):
        """
        As strain_from_correction with deps_bar_free in the DC bin, for the joint
        linearized solve; equal to it when deps_bar_free = 0.
        """
        du_hat   = fft_(du)
        grad_hat = jnp.einsum("im,jm->ijm", du_hat, iq)
        eps_hat  = 0.5 * (grad_hat + jnp.transpose(grad_hat, (1, 0, 2)))
        eps_hat  = eps_hat.at[:, :, 0].set(Nv * deps_bar_free.astype(eps_hat.dtype))
        return ifft_(eps_hat)

    # Jit the FFT-heavy pieces, not the loop (it needs Python control flow):
    # nested pmap calls must be reached through tracers. An eager pmap here
    # failed on 2 GPUs ("Sharding passed to jit does not match").
    @jit
    def zero_mean(eps_field):
        eps_hat = fft_(eps_field)
        eps_hat = eps_hat.at[:, :, 0].set(0.0)
        return ifft_(eps_hat)

    @jit
    def residual(eps_k, state, local_args, iq, stress_goal):
        sigma_k, C_tan_k, new_state = local_update(eps_k, state, *local_args)
        sigma_hat      = fft_(sigma_k)
        residual_div   = ifft_(jnp.einsum("ijm,jm->im", sigma_hat, iq))   # div(sigma), (3, Nv) -- want 0
        sigma_sum      = jnp.real(sigma_hat[:, :, 0])                     # DC bin = sum over voxels
        residual_extra = sm2sv(sigma_sum) - Nv * sm2sv(stress_goal)       # want 0
        resid_norm = jnp.sqrt(jnp.sum(residual_div ** 2) + jnp.sum(residual_extra ** 2))
        ref_norm   = jnp.linalg.norm(sigma_k) + 1e-30
        return sigma_k, C_tan_k, new_state, residual_div, residual_extra, resid_norm, ref_norm

    def linear_system(C_tan_k, iq, C0):
        """
        (A_op, M) of one Newton correction on the packed unknown: A_op negative
        semidefinite, M positive definite (test_problems_mechanics_nonlinear checks).
        """
        def A_op(x_flat):
            du, sv      = unpack(x_flat)
            eps_trial   = strain_from_u(du, sv2sm(sv), iq)
            sigma_trial = jnp.einsum("ijklm,klm->ijm", C_tan_k, eps_trial)
            sigma_hat   = fft_(sigma_trial)
            div_flat    = ifft_(jnp.einsum("ijm,jm->im", sigma_hat, iq))
            # Negated, as in solve_displacement_based: only the negated form makes
            # the bordered operator symmetric (2e-1 relative asymmetry and an indefinite
            # symmetric part otherwise). The solution is the same; CG is not: unnegated,
            # check 6's ramp diverged at toler_lin 1e-8, negated it converges in 6.
            extra_out   = -sm2sv(jnp.real(sigma_hat[:, :, 0]))
            return pack(div_flat, extra_out)

        C0_ref  = jnp.mean(C_tan_k, axis=-1) if C0 is None else C0
        K0_hat  = jnp.einsum("jm,ijkl,lm->ikm", iq.imag, C0_ref, iq.imag)
        null_pt = jnp.all(iq.imag == 0.0, axis=0)
        K0_hat  = jnp.where(null_pt[None, None, :], jnp.eye(3)[:, :, None], K0_hat)
        K0_inv  = jnp.moveaxis(jnp.linalg.inv(jnp.moveaxis(K0_hat, -1, 0)), 0, -1)

        # Macro block of M must be POSITIVE, like the displacement block (A_op is
        # -E^H C E): with A_op's sign (until 2026-11-12) M was indefinite and CG
        # needed 2.5-3x the iterations. See macro_block_preconditioner.
        if pairs:
            P_extra = macro_block_preconditioner(C0_ref, pairs, Nv, C0_ref.dtype)

        def M(x_flat):
            du, sv = unpack(x_flat)
            r_hat  = fft_(du)
            z_hat  = jnp.einsum("ikm,km->im", K0_inv, r_hat)
            z_du   = ifft_(z_hat)
            z_sv   = jnp.linalg.solve(P_extra, sv) if pairs else sv
            return pack(z_du, z_sv)

        return A_op, M

    @jit
    def correction(C_tan_k, residual_div, residual_extra, iq, C0, toler_lin):
        # +residual_extra: A_op's extra row is negated, and its RHS with it.
        bb = pack((-residual_div).reshape(-1), residual_extra)
        A_op, M = linear_system(C_tan_k, iq, C0)

        x0 = jnp.zeros_like(bb)
        if linear_solver == "gmres":
            # Left preconditioning folded in: JAX's gmres compares ||M r|| with
            # tol ||b||, mixing units (on a 0.1 mm cell it returned x0 untouched).
            restart = 50
            x_flat, _ = _jax_gmres(lambda x: M(A_op(x)), M(bb), x0, tol=toler_lin,
                                   restart=restart,
                                   maxiter=max(1, -(-maxiter_lin // restart)),
                                   solve_method="batched")
            # gmres reports neither a usable flag nor its iteration count.
            relres = jnp.linalg.norm(bb - A_op(x_flat)) / (jnp.linalg.norm(bb) + 1e-30)
            status = SolveStatus(relres <= toler_lin, -1, relres)
        else:
            # cg_best: the best iterate when capped (a capped CG can return relres > 1).
            solve = cg_solve_best if linear_solver == "cg_best" else cg_solve
            x_flat, status = solve(A_op, bb, x0, toler_lin, maxiter_lin, M=M)

        # delta's update is du's symmetric gradient; sv is applied by the caller.
        du_sol, sv_sol = unpack(x_flat)
        delta_update = strain_from_correction(du_sol, iq)
        return delta_update, sv_sol, status

    return NewtonKernels(local_update, config, zero_mean, residual, correction, linear_system)


def solve_displacement_based_nonlinear(
    n:                 Tuple[int, ...],
    xi_flat:           jnp.ndarray,
    eps_bar:           jnp.ndarray,
    local_update:      Callable[[jnp.ndarray, Any], Tuple[jnp.ndarray, jnp.ndarray, Any]],
    state_init:        Any,
    toler_lin:         float = 1e-6,
    maxiter_lin:       int = 1000,
    toler_nr:          float = 1e-8,
    maxiter_nr:        int = 50,
    C0:                jnp.ndarray | None = None,
    delta_init:        jnp.ndarray | None = None,
    control:           Tuple[Tuple[int, ...], ...] | None = None,
    stress_goal:       jnp.ndarray | None = None,
    eps_bar_free_init: jnp.ndarray | None = None,
    n_devices:       int | None = None,
    line_search:       int = 0,
    return_residual:   bool = False,
    linear_solver:     str = "cg",
    local_args:        Tuple = (),
    kernels:           NewtonKernels | None = None,
    state_on_failure:  str = "initial",
):
    """
    Newton-outer / CG-inner solve of div(sigma(eps)) = 0 for a nonlinear local
    law, under ``eps_bar`` with optional mixed BC (``control``/``stress_goal``
    as solve_displacement_based, whose FFT grad/div and bordered system it
    reuses). Each Newton iteration evaluates the stress and tangent at the
    current strain via ``local_update`` and solves the linearized correction
    ``pack(du, sv)`` by CG.

    ``local_update(eps, state, *local_args) -> (sigma, C_tan, new_state)`` is a
    per-voxel map resolved by the caller (materialmodels.assembly); ``state``
    is opaque here.

    Parameters
    ----------
    n            : grid shape
    xi_flat      : (3, Nv) frequency grid
    eps_bar      : (3, 3) macroscopic strain; stress-controlled entries ignored
    local_update : see above
    state_init   : state of the last converged increment
    toler_lin, maxiter_lin : CG tolerance and cap per correction
    toler_nr, maxiter_nr   : Newton relative tolerance and cap
    C0           : (3, 3, 3, 3) fixed preconditioner reference; None = voxel
                   mean of the current tangent each iteration
    delta_init   : (3, 3, Nv) fluctuation guess (projected to zero mean);
                   load stepping should pass the previous strain minus the new
                   baseline, or deep in plasticity Newton may not converge
    control      : (3, 3) 0/1 mask, 1 = stress-controlled (None = pure strain)
    stress_goal  : (3, 3) target stress, stress-controlled entries (None = 0)
    eps_bar_free_init : (3, 3) guess of the solved macro strain (the mixed-BC
                   analogue of delta_init)
    n_devices    : device cap for the FFTs (None = all)
    line_search  : max step halvings of a backtracking search on the residual
                   (0 = full steps)
    return_residual : also return the relative residual as a sixth value
    linear_solver : "cg", "cg_best" (best iterate when capped,
                   solvers.krylov.cg.cg_solve_best) or "gmres" (restart 50,
                   ~1.8x cost) per correction. A cracked phase-field DP tangent
                   is non-symmetric and can be indefinite; GMRES helped at a
                   snap-through (sim/sim/13_small_rve) -- measured before the
                   mixed-BC preconditioner fix, after which CG is as fast as on
                   the symmetric part: raise maxiter_lin first
    local_args   : extra traced arguments of ``local_update`` (e.g. damage):
                   new values cost no recompilation
    kernels      : NewtonKernels for this problem (checked); None compiles per call
    state_on_failure : state returned when not converged: "initial" (default,
                   ``state_init``) or "trial" (return-mapped at the returned
                   strain, for problems.fracture's driving force)

    Returns
    -------
    eps, sigma : (3, 3, Nv); sigma return-mapped from ``state_init``
    state      : final state (see ``state_on_failure``)
    converged  : residual of the returned strain below toler_nr (the strain of
                 the last correction included)
    n_iter     : Newton iterations run
    residual   : relative residual, with ``return_residual`` only

    The resolved macro strain is ``jnp.mean(eps, axis=-1)``.
    """
    if linear_solver not in _LINEAR_SOLVERS:
        raise ValueError(
            f"linear_solver must be one of {_LINEAR_SOLVERS}, got {linear_solver!r}")
    if state_on_failure not in ("initial", "trial"):
        raise ValueError(
            f"state_on_failure must be 'initial' or 'trial', got {state_on_failure!r}")
    control = control if control is not None else _ZERO_CONTROL
    if kernels is None:
        kernels = build_newton_kernels(n, local_update, control=control, maxiter_lin=maxiter_lin,
                                       n_devices=n_devices, linear_solver=linear_solver)
    else:
        kernels.check(local_update,
                      _kernel_config(n, control, maxiter_lin, n_devices, linear_solver))
    n = kernels.config[0]
    Nv = prod(n)
    iq = 1j * nyquist_safe_xi(xi_flat, n)  # (3, Nv)

    pairs = _active_pairs(control)
    sv2sm = partial(_sv2sm, pairs=pairs)
    control_arr = jnp.asarray(control, dtype=eps_bar.dtype)
    stress_goal = jnp.zeros((3, 3), dtype=eps_bar.dtype) if stress_goal is None else stress_goal
    local_args = tuple(local_args)

    eps0  = jnp.ones((3, 3, Nv)) * (eps_bar * (1.0 - control_arr))[:, :, None]
    delta = jnp.zeros((3, 3, Nv)) if delta_init is None else delta_init
    eps_bar_free = jnp.zeros((3, 3), dtype=eps_bar.dtype) if eps_bar_free_init is None else eps_bar_free_init
    # Project delta_init to zero mean: the macro strain is eps0 + eps_bar_free.
    # A warm start with a nonzero mean can satisfy div(sigma) = 0 short of the
    # target and report false convergence.
    delta = kernels.zero_mean(delta)

    def evaluate(delta, eps_bar_free):
        """
        Strain of the iterate with its stress, tangent, state and residual, always
        return-mapped from state_init (see below).
        """
        eps_k = eps0 + jnp.ones((3, 3, Nv)) * eps_bar_free[:, :, None] + delta
        return eps_k, kernels.residual(eps_k, state_init, local_args, iq, stress_goal)

    converged = False
    n_iter = 0
    mon = get_monitor()
    for n_iter in range(1, maxiter_nr + 1):
        # One monitored stage per iteration; the float()/bool() force it to the host.
        with mon.stage("newton", n_iter) as it:
            eps_k, (sigma_k, C_tan_k, new_state, residual_div, residual_extra,
                    resid_norm_j, ref_norm_j) = evaluate(delta, eps_bar_free)

            resid_norm = float(resid_norm_j)
            ref_norm   = float(ref_norm_j)
            it.note(f"res={resid_norm / ref_norm:.3e}")
            if resid_norm / ref_norm < toler_nr:
                converged = True
                break

            delta_update, sv_sol, cg_status = kernels.correction(
                C_tan_k, residual_div, residual_extra, iq, C0, toler_lin)
            it.note(format_status("cg", cg_status))

            d_ebf = sv2sm(sv_sol)
            step = 1.0
            if line_search:
                # Backtracking: the full step is kept if it reduces the residual at all,
                # else up to ``line_search`` halvings, taking the smallest residual.
                best = (float("inf"), 1.0)
                for _ in range(int(line_search) + 1):
                    r_try = float(evaluate(delta + step * delta_update,
                                           eps_bar_free + step * d_ebf)[1][5])
                    if r_try < best[0]:
                        best = (r_try, step)
                    if r_try < resid_norm:
                        break
                    step *= 0.5
                step = best[1]
                if step != 1.0:
                    it.note(f"step={step:g}")

            delta = delta + step * delta_update
            eps_bar_free = eps_bar_free + step * d_ebf
            # The return maps from state_init, the last CONVERGED state, frozen for
            # the whole increment. Advancing it per iteration ratchets plastic flow and
            # drifts the stress: stalled ~1e-7 residuals at ~10 iterations, and past
            # eps_11 ~ 0.03 on a confined DP matrix outright divergence (152^3 tangled
            # RVE; frozen: 8 iterations, test_problems_mechanics_nonlinear check 4).
    else:
        # Evaluate the strain of the last correction too: if it passes, the solve
        # converged (it used to be reported failed).
        eps_k, (sigma_k, _, new_state, _, _, resid_norm_j, ref_norm_j) = evaluate(
            delta, eps_bar_free)
        resid_norm = float(resid_norm_j)
        ref_norm   = float(ref_norm_j)
        converged  = bool(resid_norm / ref_norm < toler_nr)

    # One consistent evaluation at the returned strain; a failed solve returns
    # state_init unless the trial state was asked for.
    state = new_state if (converged or state_on_failure == "trial") else state_init
    if return_residual:
        # Relative residual of the RETURNED strain, same measure as the
        # convergence test above -- for a failed solve, how far it got.
        return eps_k, sigma_k, state, converged, n_iter, resid_norm / ref_norm
    return eps_k, sigma_k, state, converged, n_iter
