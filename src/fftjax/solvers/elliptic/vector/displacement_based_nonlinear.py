"""
Displacement-based Newton-Krylov solve of div(sigma(eps)) = 0 for a nonlinear
local law (plasticity, cure eigenstrain, phase-field fracture), with mixed
strain/stress BC: Newton outer loop, CG / GMRES on each linearized
correction. ``build_newton_kernels`` compiles the FFT-heavy pieces once per
problem; ``solve_displacement_based_nonlinear`` runs one load point. The
linear counterpart is solvers.elliptic.vector.displacement_based; the load
path and material state live in problems.inelastic.
"""

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

from functools import partial
from typing import Any, Callable, Tuple
from math import prod

from jax import jit
import jax.numpy as jnp
from jax.scipy.sparse.linalg import gmres as _jax_gmres

from fftjax.materialmodels.stiffness import as_stiffness
from fftjax.operators.green import nyquist_safe_xi
from fftjax.solvers.elliptic.vector.mixed_bc import (
    _ZERO_CONTROL, _active_pairs, macro_block_preconditioner, sv2sm as _sv2sm, sm2sv as _sm2sv,
)
from fftjax.solvers.krylov.bicgstab import bicgstab_solve
from fftjax.solvers.krylov.cg import cg_solve_best
from fftjax.solvers.slabs import Spectral, run_on_slabs, single_slab
from fftjax.solvers.types import SolveStatus
from fftjax.utils.monitor import format_status, get_monitor


_LINEAR_SOLVERS = ("cg", "cg_best", "gmres", "bicgstab")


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
    local_update:  Callable[..., Tuple[jnp.ndarray, Any, Any]],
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
    sv2sm = partial(_sv2sm, pairs=pairs)
    sm2sv = partial(_sm2sv, pairs=pairs)
    # jax's gmres reduces its inner products locally: one device only.
    devices = 1 if linear_solver == "gmres" else n_devices

    # The FFT pieces run on run_on_slabs (one shard_map when split); local_update
    # stays outside it, in the jit, where XLA partitions the per-voxel map along
    # the sharded fields (it closes over full-grid data such as phase). The DC
    # bin, the macro strain unknowns and their readout live on slab.on_dc.

    def strain_from_u(du, deps_bar_free, iq, slab):
        """
        Symmetric gradient of a displacement-like unknown, deps_bar_free in the
        DC bin (zero: the zero-mean update of a Newton correction).
        """
        du_hat   = slab.fft(du)
        grad_hat = jnp.einsum("im,jm->ijm", du_hat, iq)
        eps_hat  = 0.5 * (grad_hat + jnp.transpose(grad_hat, (1, 0, 2)))
        dc = jnp.where(slab.on_dc, Nv * deps_bar_free.astype(eps_hat.dtype), eps_hat[:, :, 0])
        return slab.ifft(eps_hat.at[:, :, 0].set(dc))

    def linear_system_on(C_tan, iq, C0_ref, slab):
        """
        (A_op, M) of one Newton correction on the packed unknown: A_op negative
        semidefinite, M positive definite (test_solvers_displacement_nonlinear checks).
        """
        Nv_local = slab.nv

        def unpack(x_flat):
            return x_flat[: 3 * Nv_local].reshape(3, Nv_local), x_flat[3 * Nv_local:]

        def pack(du, sv):
            return jnp.concatenate([du.reshape(-1), sv])

        def A_op(x_flat):
            du, sv      = unpack(x_flat)
            sigma_trial = C_tan.apply(strain_from_u(du, sv2sm(sv), iq, slab))
            sigma_hat   = slab.fft(sigma_trial)
            div_flat    = slab.ifft(jnp.einsum("ijm,jm->im", sigma_hat, iq))
            # Negated, as in solve_displacement_based: only the negated form makes
            # the bordered operator symmetric (2e-1 relative asymmetry and an indefinite
            # symmetric part otherwise). The solution is the same; CG is not: unnegated,
            # check 6's ramp diverged at toler_lin 1e-8, negated it converges in 6.
            extra_out   = jnp.where(slab.on_dc, -sm2sv(jnp.real(sigma_hat[:, :, 0])), 0.0)
            return pack(div_flat, extra_out)

        K0_hat  = jnp.einsum("jm,ijkl,lm->ikm", iq.imag, C0_ref, iq.imag)
        null_pt = jnp.all(iq.imag == 0.0, axis=0)
        K0_hat  = jnp.where(null_pt[None, None, :], jnp.eye(3)[:, :, None], K0_hat)
        K0_inv  = jnp.moveaxis(jnp.linalg.inv(jnp.moveaxis(K0_hat, -1, 0)), 0, -1)

        # Macro block of M must be POSITIVE, like the displacement block (A_op is
        # -E^H C E): with A_op's sign (until 2026-11-12) M was indefinite and CG
        # needed 2.5-3x the iterations. See macro_block_preconditioner.
        P_extra = macro_block_preconditioner(C0_ref, pairs, Nv, C0_ref.dtype) if pairs else None

        def M(x_flat):
            du, sv = unpack(x_flat)
            z_du   = slab.ifft(jnp.einsum("ikm,km->im", K0_inv, slab.fft(du)))
            z_sv   = sv if P_extra is None else jnp.linalg.solve(P_extra, sv)
            return pack(z_du, z_sv)

        return A_op, M, pack, unpack

    def linear_system(C_tan_k, iq, C0):
        """Single-device (A_op, M) of one correction, for inspection."""
        C_tan = as_stiffness(C_tan_k)
        C0_ref = C_tan.mean() if C0 is None else C0
        A_op, M, _, _ = linear_system_on(C_tan, iq, C0_ref, single_slab(n))
        return A_op, M

    @jit
    def zero_mean(eps_field):
        def body(eps, slab):
            eps_hat = slab.fft(eps)
            return slab.ifft(eps_hat.at[:, :, 0].set(jnp.where(slab.on_dc, 0.0, eps_hat[:, :, 0])))
        return run_on_slabs(body, n, n_devices, (eps_field,), in_ndims=(3,), out_ndims=3)

    @jit
    def residual(eps_k, state, local_args, iq, stress_goal):
        sigma_k, C_tan_k, new_state = local_update(eps_k, state, *local_args)

        def body(sigma, iq, slab):
            sigma_hat = slab.fft(sigma)
            div = slab.ifft(jnp.einsum("ijm,jm->im", sigma_hat, iq))   # div(sigma) -- want 0
            # DC bin = sum over voxels, held by one device
            sigma_sum = slab.psum(jnp.where(slab.on_dc, jnp.real(sigma_hat[:, :, 0]), 0.0))
            return div, sigma_sum

        residual_div, sigma_sum = run_on_slabs(body, n, n_devices, (sigma_k, iq),
                                               in_ndims=(3, Spectral(2)), out_ndims=(2, None))
        residual_extra = sm2sv(sigma_sum) - Nv * sm2sv(stress_goal)       # want 0
        resid_norm = jnp.sqrt(jnp.sum(residual_div ** 2) + jnp.sum(residual_extra ** 2))
        ref_norm   = jnp.linalg.norm(sigma_k) + 1e-30
        return sigma_k, C_tan_k, new_state, residual_div, residual_extra, resid_norm, ref_norm

    @jit
    def correction(C_tan_k, residual_div, residual_extra, iq, C0, toler_lin):
        C_tan = as_stiffness(C_tan_k)
        C0_ref = C_tan.mean() if C0 is None else C0

        # Traced values enter shard_map as arguments, never by closure.
        def body(C_tan, residual_div, iq, residual_extra, C0_ref, toler_lin, slab):
            A_op, M, pack, unpack = linear_system_on(C_tan, iq, C0_ref, slab)
            # +residual_extra: A_op's extra row is negated, and its RHS with it.
            bb = pack(-residual_div, jnp.where(slab.on_dc, residual_extra, 0.0))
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
            elif linear_solver == "bicgstab":
                x_flat, status = bicgstab_solve(A_op, bb, x0, toler_lin, maxiter_lin, M=M,
                                                axis_name=slab.axis_name)
            elif linear_solver == "cg_best":
                # The best iterate when capped (a capped CG can return relres > 1).
                x_flat, status = cg_solve_best(A_op, bb, x0, toler_lin, maxiter_lin, M=M,
                                               axis_name=slab.axis_name)
            else:
                x_flat, status = slab.cg(A_op, bb, x0, toler_lin, maxiter_lin, M=M)

            # delta's update is du's symmetric gradient; sv is applied by the caller.
            du_sol, sv_sol = unpack(x_flat)
            delta_update = strain_from_u(du_sol, jnp.zeros((3, 3), du_sol.dtype), iq, slab)
            return delta_update, slab.psum(sv_sol), status

        return run_on_slabs(body, n, devices,
                            (C_tan, residual_div, iq, residual_extra, C0_ref, toler_lin),
                            in_ndims=(C_tan.partition_spec(), 2, Spectral(2), None, None, None),
                            out_ndims=(3, None, None))

    return NewtonKernels(local_update, config, zero_mean, residual, correction, linear_system)


def solve_displacement_based_nonlinear(
    n:                 Tuple[int, ...],
    xi_flat:           jnp.ndarray,
    eps_bar:           jnp.ndarray,
    local_update:      Callable[..., Tuple[jnp.ndarray, Any, Any]],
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
) -> tuple[Any, ...]:
    """
    Newton-outer / CG-inner solve of div(sigma(eps)) = 0 for a nonlinear local
    law, under ``eps_bar`` with optional mixed BC (``control``/``stress_goal``
    as solve_displacement_based, whose FFT grad/div and bordered system it
    reuses). Each Newton iteration evaluates the stress and tangent at the
    current strain via ``local_update`` and solves the linearized correction
    ``pack(du, sv)`` by CG.

    ``local_update(eps, state, *local_args) -> (sigma, C_tan, new_state)`` is a
    per-voxel map resolved by the caller (materialmodels.assembly); ``C_tan`` a
    StiffnessField (MandelStiffness for a tangent) or a (3, 3, 3, 3, Nv) array;
    ``state`` is opaque here.

    Parameters
    ----------
    n            : grid shape
    xi_flat      : (3, Nh) frequency grid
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
    n_devices    : device cap for domain decomposition (None = all); gmres runs on one
    line_search  : max step halvings of a backtracking search on the residual
                   (0 = full steps)
    return_residual : also return the relative residual as a sixth value
    linear_solver : "cg", "cg_best" (best iterate when capped,
                   solvers.krylov.cg.cg_solve_best), "gmres" (restart 50,
                   ~1.8x cost, one device) or "bicgstab" (non-symmetric, two
                   matvecs per step, domain-decomposed) per correction. A cracked phase-field DP tangent
                   is non-symmetric and can be indefinite; GMRES helped at a
                   snap-through (sim/sim/13_small_rve) -- measured before the
                   mixed-BC preconditioner fix, after which CG is as fast as on
                   the symmetric part: raise maxiter_lin first
    local_args   : extra traced arguments of ``local_update`` (e.g. damage):
                   new values cost no recompilation
    kernels      : NewtonKernels for this problem (checked); None compiles per call
    state_on_failure : state returned when not converged: "initial" (default,
                   ``state_init``) or "trial" (return-mapped at the returned
                   strain, for problems.phasefield_fracture's driving force)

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
    iq = 1j * nyquist_safe_xi(xi_flat, n)  # (3, Nh)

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
            # RVE; frozen: 8 iterations, test_solvers_displacement_nonlinear check 4).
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
