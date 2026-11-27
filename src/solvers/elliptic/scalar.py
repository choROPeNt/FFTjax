"""
Scalar elliptic FFT-CG solves: the AT2 phase-field damage equation
(``solve_damage_helmholtz_cg``, scalar or per-voxel Gc) and steady-state
scalar transport homogenization -- heat conduction or Fickian diffusion
(``solve_scalar_transport``, ``ScalarTransportSolver``).
"""

import utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

from functools import partial
from math import prod

import jax
import jax.numpy as jnp

from operators.fft_distributed import (
    choose_device_count, distributed_fft_flat, distributed_ifft_flat,
    gather_x_slabs, pfft3d_flat, pifft3d_flat, split_x_slabs,
)
from operators.green import nyquist_safe_xi
from solvers.elliptic.base import EllipticSolver
from solvers.krylov.cg import cg_solve, cg_solve_pmap
from solvers.types import EllipticSolution, SolveStatus


@partial(jax.jit, static_argnames=("n", "maxiter", "n_devices"))
def solve_damage_helmholtz_cg(
    H_field: jnp.ndarray,
    xi_flat: jnp.ndarray,
    n: tuple[int, ...],
    l0: float,
    Gc: float,
    d_prev: jnp.ndarray,
    toler_cg: float = 1e-4,
    maxiter: int = 300,
    eta: float = 0.0,
    dt: float = 1.0,
    k: float | jnp.ndarray = 0.0,
    n_devices: int | None = None,
    d_floor: jnp.ndarray | None = None,
    x0: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, SolveStatus]:
    """
    PCG solve of the AT2 damage equation with viscous regularization (Schneider
    & Kaestner 2025, eq. 33); per-voxel Gc dispatches to the divergence form.

        (Gc/l0 + eta/dt + 2(1-k)H) d - Gc l0 lap(d) = 2(1-k)H + (eta/dt) d_n

    Linear because -g'(d) = 2(1-k)(1-d) is affine in d. eta > 0 slows the
    damage rate so a crack grows gradually instead of snapping through. At
    k = 1 a voxel is immune to its own driving force. Irreversibility:
    d = max(d_floor, d_cg).

    Parameters
    ----------
    H_field  : (Nv,) driving force / history psi+
    xi_flat  : (ndim, Nv) frequency grid
    n        : grid shape (static)
    l0       : length scale
    Gc       : scalar, or (Nv,) for the heterogeneous solve
    d_prev   : (Nv,) d_n, the last CONVERGED increment's damage: the viscous
               reference. In a staggered loop not the previous sweep's, or the
               viscous term vanishes at the fixed point. Default of d_floor, x0
    d_floor  : (Nv,) irreversibility floor (None = d_prev)
    x0       : (Nv,) CG initial guess (None = d_floor)
    toler_cg : CG relative tolerance
    maxiter  : CG cap (static)
    eta, dt  : viscosity and step
    k        : residual stiffness, scalar or (Nv,); must match the one that
               degraded the stiffness H_field came from
    n_devices: device cap for domain decomposition (None = all)

    Returns
    -------
    d      : (Nv,) damage in [0, 1]
    status : SolveStatus of the CG solve
    """
    if jnp.ndim(Gc) > 0:
        return _solve_damage_helmholtz_cg_het(
            H_field, xi_flat, n, l0, Gc, d_prev, toler_cg, maxiter, eta, dt, k, n_devices,
            d_floor=d_floor, x0=x0,
        )
    floor = d_prev if d_floor is None else d_floor
    x0 = floor if x0 is None else x0
    resolved_n_devices = choose_device_count(n, n_devices)
    if resolved_n_devices > 1:
        return _solve_damage_helmholtz_cg_sharded(
            H_field, xi_flat, n, l0, Gc, d_prev, floor, x0, toler_cg, maxiter, eta, dt, k,
            resolved_n_devices,
        )

    xi_sq = jnp.sum(xi_flat ** 2, axis=0)   # |ξ|²  (Nv,) -- even power, no Nyquist issue
    eta_dt = eta / dt
    driving = 2.0 * (1.0 - k) * H_field   # -g'(d)·ψ⁺, affine-in-d term folded into the mass coefficient below

    def fft_(v):
        return distributed_fft_flat(v, n, n_devices=1)

    def ifft_(v_hat):
        return distributed_ifft_flat(v_hat, n, n_devices=1)

    def A_op(v_flat):
        lap_v = ifft_(-xi_sq * fft_(v_flat))
        mass_v = (Gc / l0 + eta_dt + driving) * v_flat
        return mass_v - Gc * l0 * lap_v

    driving_avg = jnp.mean(driving)
    P_denom = Gc / l0 + eta_dt + driving_avg + Gc * l0 * xi_sq

    def P_op(v_flat):
        return ifft_(fft_(v_flat) / P_denom)

    bb = driving + eta_dt * d_prev

    d_cg, status = cg_solve(A_op, bb, x0, toler_cg, maxiter, M=P_op)

    d = jnp.maximum(floor, d_cg)
    return jnp.clip(d, 0.0, 1.0), status


def _solve_damage_helmholtz_cg_sharded(H_field, xi_flat, n, l0, Gc, d_prev, d_floor, x0, toler_cg, maxiter, eta, dt, k, n_devices):
    """``solve_damage_helmholtz_cg`` for ``n_devices > 1``: split once, one pmap'd ``cg_solve_pmap``, gather at the end."""
    n_local = (n[0] // n_devices, n[1], n[2])
    eta_dt = eta / dt
    xi_sq = jnp.sum(xi_flat ** 2, axis=0)
    driving = 2.0 * (1.0 - k) * H_field
    driving_avg = jnp.mean(driving)
    P_denom = Gc / l0 + eta_dt + driving_avg + Gc * l0 * xi_sq

    driving_sharded = split_x_slabs(driving, n_devices)
    xi_sq_sharded = split_x_slabs(xi_sq, n_devices)
    d_prev_sharded = split_x_slabs(d_prev, n_devices)
    d_floor_sharded = split_x_slabs(d_floor, n_devices)
    x0_sharded = split_x_slabs(x0, n_devices)
    P_denom_sharded = split_x_slabs(P_denom, n_devices)

    def solve_local(driving_local, xi_sq_local, d_prev_local, d_floor_local, x0_local, P_denom_local):
        def fft_(v):
            return pfft3d_flat(v, n_local, "i")

        def ifft_(v_hat):
            return pifft3d_flat(v_hat, n_local, "i")

        def A_op(v_flat):
            lap_v = ifft_(-xi_sq_local * fft_(v_flat))
            mass_v = (Gc / l0 + eta_dt + driving_local) * v_flat
            return mass_v - Gc * l0 * lap_v

        def P_op(v_flat):
            return ifft_(fft_(v_flat) / P_denom_local)

        bb = driving_local + eta_dt * d_prev_local
        d_cg, status = cg_solve_pmap(A_op, bb, x0_local, toler_cg, maxiter, axis_name="i", M=P_op)
        d_local = jnp.maximum(d_floor_local, d_cg)
        return jnp.clip(d_local, 0.0, 1.0), status

    d_sharded, status_sharded = jax.pmap(solve_local, axis_name="i")(
        driving_sharded, xi_sq_sharded, d_prev_sharded, d_floor_sharded, x0_sharded, P_denom_sharded,
    )
    return gather_x_slabs(d_sharded), jax.tree_util.tree_map(lambda v: v[0], status_sharded)


@partial(jax.jit, static_argnames=("n", "maxiter", "n_devices"))
def _solve_damage_helmholtz_cg_het(
    H_field: jnp.ndarray,
    xi_flat: jnp.ndarray,
    n: tuple[int, ...],
    l0: float,
    Gc: jnp.ndarray,
    d_prev: jnp.ndarray,
    toler_cg: float = 1e-4,
    maxiter: int = 300,
    eta: float = 0.0,
    dt: float = 1.0,
    k: float | jnp.ndarray = 0.0,
    n_devices: int | None = None,
    d_floor: jnp.ndarray | None = None,
    x0: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, SolveStatus]:
    """
    Damage solve for a per-voxel Gc(x): the gradient term's derivative is
    div(Gc grad d), not Gc lap(d) (they differ by grad Gc . grad d, also at
    sharp interfaces), so the homogeneous operator would solve the wrong
    equation.

        (Gc/l0 + eta/dt + 2(1-k)H) d - l0 div(Gc grad d) = 2(1-k)H + (eta/dt) d_n

    Three FFT round trips per matvec (gradient and divergence need
    nyquist_safe_xi); preconditioned with Gc0 = mean(Gc). Parameters and
    returns as solve_damage_helmholtz_cg with Gc (Nv,).
    """
    floor = d_prev if d_floor is None else d_floor
    x0 = floor if x0 is None else x0
    resolved_n_devices = choose_device_count(n, n_devices)
    if resolved_n_devices > 1:
        return _solve_damage_helmholtz_cg_het_sharded(
            H_field, xi_flat, n, l0, Gc, d_prev, floor, x0, toler_cg, maxiter, eta, dt, k,
            resolved_n_devices,
        )

    iq = 1j * nyquist_safe_xi(xi_flat, n)   # (ndim, Nv) -- odd-power ξ, needs Nyquist zeroing
    eta_dt = eta / dt
    driving = 2.0 * (1.0 - k) * H_field

    def fft_(v):
        return distributed_fft_flat(v, n, n_devices=1)

    def ifft_(v_hat):
        return distributed_ifft_flat(v_hat, n, n_devices=1)

    def fft_vec(v):
        return distributed_fft_flat(v, n, n_devices=1)

    def ifft_vec(v_hat):
        return distributed_ifft_flat(v_hat, n, n_devices=1)

    def div_Gc_grad(v_flat):
        """div(Gc(x) * grad(v_flat)) via gradient -> real-space Gc multiply -> divergence."""
        grad = ifft_vec(iq * fft_(v_flat)[None, :])   # (ndim, Nv) real
        q_hat = fft_vec(Gc[None, :] * grad)             # Gc(x) applied in real space
        return ifft_(jnp.sum(iq * q_hat, axis=0))

    def A_op(v_flat):
        mass_v = (Gc / l0 + eta_dt + driving) * v_flat
        return mass_v - l0 * div_Gc_grad(v_flat)

    Gc0 = jnp.mean(Gc)
    xi_sq = jnp.sum(xi_flat ** 2, axis=0)
    driving_avg = jnp.mean(driving)
    P_denom = Gc0 / l0 + eta_dt + driving_avg + Gc0 * l0 * xi_sq

    def P_op(v_flat):
        return ifft_(fft_(v_flat) / P_denom)

    bb = driving + eta_dt * d_prev

    d_cg, status = cg_solve(A_op, bb, x0, toler_cg, maxiter, M=P_op)

    d = jnp.maximum(floor, d_cg)
    return jnp.clip(d, 0.0, 1.0), status


def _solve_damage_helmholtz_cg_het_sharded(H_field, xi_flat, n, l0, Gc, d_prev, d_floor, x0, toler_cg, maxiter, eta, dt, k, n_devices):
    """``_solve_damage_helmholtz_cg_het`` for ``n_devices > 1``: split once, one pmap'd ``cg_solve_pmap``."""
    n_local = (n[0] // n_devices, n[1], n[2])
    iq = 1j * nyquist_safe_xi(xi_flat, n)
    eta_dt = eta / dt
    driving = 2.0 * (1.0 - k) * H_field
    Gc0 = jnp.mean(Gc)
    xi_sq = jnp.sum(xi_flat ** 2, axis=0)
    driving_avg = jnp.mean(driving)
    P_denom = Gc0 / l0 + eta_dt + driving_avg + Gc0 * l0 * xi_sq

    iq_sharded = split_x_slabs(iq, n_devices)
    Gc_sharded = split_x_slabs(Gc, n_devices)
    driving_sharded = split_x_slabs(driving, n_devices)
    d_prev_sharded = split_x_slabs(d_prev, n_devices)
    d_floor_sharded = split_x_slabs(d_floor, n_devices)
    x0_sharded = split_x_slabs(x0, n_devices)
    P_denom_sharded = split_x_slabs(P_denom, n_devices)

    def solve_local(iq_local, Gc_local, driving_local, d_prev_local, d_floor_local, x0_local, P_denom_local):
        def fft_(v):
            return pfft3d_flat(v, n_local, "i")

        def ifft_(v_hat):
            return pifft3d_flat(v_hat, n_local, "i")

        def div_Gc_grad(v_flat):
            grad = ifft_(iq_local * fft_(v_flat)[None, :])   # (ndim, Nv_local) real
            q_hat = fft_(Gc_local[None, :] * grad)
            return ifft_(jnp.sum(iq_local * q_hat, axis=0))

        def A_op(v_flat):
            mass_v = (Gc_local / l0 + eta_dt + driving_local) * v_flat
            return mass_v - l0 * div_Gc_grad(v_flat)

        def P_op(v_flat):
            return ifft_(fft_(v_flat) / P_denom_local)

        bb = driving_local + eta_dt * d_prev_local
        d_cg, status = cg_solve_pmap(A_op, bb, x0_local, toler_cg, maxiter, axis_name="i", M=P_op)
        d_local = jnp.maximum(d_floor_local, d_cg)
        return jnp.clip(d_local, 0.0, 1.0), status

    d_sharded, status_sharded = jax.pmap(solve_local, axis_name="i")(
        iq_sharded, Gc_sharded, driving_sharded, d_prev_sharded, d_floor_sharded, x0_sharded, P_denom_sharded,
    )
    return gather_x_slabs(d_sharded), jax.tree_util.tree_map(lambda v: v[0], status_sharded)


@partial(jax.jit, static_argnames=("n", "maxiter", "heterogeneous"))
def _bounded_damage_reduced_cg(driving, Gc, d_prev, eta_dt, l0, free, fixed, x0,
                               xi_flat, n, toler_cg, maxiter, heterogeneous):
    """
    One active-set pass of solve_damage_helmholtz_bounded: CG on the reduced
    operator P A P + (I - P), P = diag(free) (SPD on the free voxels, identity
    on the held ones), preconditioned alike. Also returns the gradient A d - b
    that decides which held voxels to release.
    """
    fft_ = lambda v: distributed_fft_flat(v, n, n_devices=1)
    ifft_ = lambda v: distributed_ifft_flat(v, n, n_devices=1)
    xi_sq = jnp.sum(xi_flat ** 2, axis=0)
    if heterogeneous:
        iq = 1j * nyquist_safe_xi(xi_flat, n)

        def diffusion(v):
            grad = ifft_(iq * fft_(v)[None, :])
            return l0 * ifft_(jnp.sum(iq * fft_(Gc[None, :] * grad), axis=0))
        Gc0 = jnp.mean(Gc)
    else:
        def diffusion(v):
            return Gc * l0 * ifft_(-xi_sq * fft_(v))
        Gc0 = Gc

    def A(v):
        return (Gc / l0 + eta_dt + driving) * v - diffusion(v)

    P_denom = Gc0 / l0 + eta_dt + jnp.mean(driving) + Gc0 * l0 * xi_sq
    bb = driving + eta_dt * d_prev

    def A_red(v):
        return jnp.where(free, A(jnp.where(free, v, 0.0)), v)

    def M_red(v):
        return jnp.where(free, ifft_(fft_(jnp.where(free, v, 0.0)) / P_denom), v)

    rhs = jnp.where(free, bb - A(fixed), fixed)
    d, status = cg_solve(A_red, rhs, x0, toler_cg, maxiter, M=M_red)
    return d, A(d) - bb, status


def solve_damage_helmholtz_bounded(
    H_field: jnp.ndarray,
    xi_flat: jnp.ndarray,
    n: tuple[int, ...],
    l0: float,
    Gc: float | jnp.ndarray,
    d_prev: jnp.ndarray,
    lower: jnp.ndarray,
    upper: float | jnp.ndarray,
    toler_cg: float = 1e-4,
    maxiter: int = 300,
    eta: float = 0.0,
    dt: float = 1.0,
    k: float | jnp.ndarray = 0.0,
    x0: jnp.ndarray | None = None,
    max_active_iters: int = 30,
) -> tuple[jnp.ndarray, SolveStatus]:
    """
    The damage subproblem with its bounds, lower <= d <= upper, solved as the
    bound-constrained minimization (primal-dual active set) rather than solved
    and clipped: where a bound is active, the clipped field is not the
    minimizer (post-peak 60^3 states: bounds active in 18k-48k voxels, clipped
    field off by up to 0.12; sim/sim/14_root_cause). Same operator as
    solve_damage_helmholtz_cg, homogeneous or heterogeneous Gc.

    Hold voxels outside the box at their bound, solve the rest, release held
    voxels whose gradient points inside, hold free ones that left; stop when
    the sets repeat (4-11 passes; verified against L-BFGS-B to 1.5e-6). Single
    device.

    Returns
    -------
    d      : (Nv,) damage in [lower, upper]
    status : SolveStatus: last CG converged AND sets settled, CG iterations
             summed over the passes
    """
    heterogeneous = bool(jnp.ndim(Gc) > 0)
    dtype = H_field.dtype
    Gc_arg = (jnp.broadcast_to(jnp.asarray(Gc, dtype=dtype), H_field.shape)
              if heterogeneous else float(Gc))
    driving = 2.0 * (1.0 - k) * H_field
    lower = jnp.broadcast_to(jnp.asarray(lower, dtype=dtype), H_field.shape)
    upper = jnp.broadcast_to(jnp.asarray(upper, dtype=dtype), H_field.shape)
    pinned = lower >= upper                     # floor already at the ceiling
    hi = pinned
    lo = jnp.zeros_like(hi)
    d = jnp.clip(lower if x0 is None else x0, lower, upper)
    eta_dt = eta / dt
    settled = False
    iterations = 0
    for _ in range(max_active_iters):
        free = ~(hi | lo)
        fixed = jnp.where(hi, upper, jnp.where(lo, lower, 0.0))
        d, grad, status = _bounded_damage_reduced_cg(
            driving, Gc_arg, d_prev, eta_dt, l0, free, fixed,
            jnp.where(free, d, fixed), xi_flat, n, toler_cg, maxiter, heterogeneous)
        iterations = iterations + status.iterations
        new_hi = (hi & ((grad <= 0.0) | pinned)) | (free & (d > upper))
        new_lo = ((lo & (grad >= 0.0)) | (free & (d < lower))) & ~new_hi
        if bool(jnp.all(new_hi == hi)) and bool(jnp.all(new_lo == lo)):
            settled = True
            break
        hi, lo = new_hi, new_lo
    return jnp.clip(d, lower, upper), SolveStatus(jnp.logical_and(status.converged, settled),
                                                  iterations, status.residual)


_ZERO_CONTROL_1D = (0, 0, 0)


@partial(jax.jit, static_argnames=("n", "control", "maxiter", "n_devices"))
def solve_scalar_transport(
    n:          tuple[int, ...],
    K_field:    jnp.ndarray,
    xi_flat:    jnp.ndarray,
    grad_bar:   jnp.ndarray,
    control:    tuple[int, int, int] = _ZERO_CONTROL_1D,
    flux_goal:  jnp.ndarray | None = None,
    toler_lin:  float = 1e-6,
    maxiter:    int = 1000,
    K0:         jnp.ndarray | None = None,
    n_devices: int | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, SolveStatus]:
    """
    Steady periodic scalar transport (heat conduction, Fickian diffusion)
    with mixed gradient/flux BC; the scalar analogue of ``solve_displacement_based``.

    With u = grad_bar . x + u' (u' periodic) and flux = -K grad u, solves

        div(K grad u') = -div(K grad_bar)

    by CG for ``pack(u', sv)``; the gradient correction of flux-controlled
    directions sits in the DC bin of the gradient.

    Parameters
    ----------
    n         : grid shape (static)
    K_field   : (3, 3, Nv) conductivity or diffusivity (materialmodels.assembly.assemble_K_field)
    xi_flat   : (3, Nv) frequencies
    grad_bar  : (3,) macroscopic gradient; flux-controlled entries ignored
    control   : (3,) static 0/1 mask, 1 = flux-controlled
    flux_goal : (3,) target flux, flux-controlled entries only (None = 0)
    toler_lin : CG relative tolerance
    maxiter   : CG iteration cap (static)
    K0        : (3, 3) reference tensor for the preconditioner 1/(xi.K0.xi);
                default: voxel mean of K_field
    n_devices : device cap for the FFTs (None = all)

    Returns
    -------
    grad, flux   : (3, Nv) gradient and flux
    u_prime      : (Nv,) periodic fluctuation, defined up to a constant
    delta        : (3, Nv) gradient correction
    grad_bar_out : (3,) macroscopic gradient, flux-controlled entries solved
    status       : SolveStatus of the CG solve
    """
    Nv = prod(n)
    active = tuple(i for i in range(3) if control[i])
    control_arr = jnp.asarray(control, dtype=grad_bar.dtype)

    iq = 1j * nyquist_safe_xi(xi_flat, n)

    def fft_(v):
        return distributed_fft_flat(v, n, n_devices=n_devices)

    def ifft_(v_hat):
        return distributed_ifft_flat(v_hat, n, n_devices=n_devices)

    def fft_vec(v):
        return distributed_fft_flat(v, n, n_devices=n_devices)

    def ifft_vec(v_hat):
        return distributed_ifft_flat(v_hat, n, n_devices=n_devices)

    def sv2full(sv):
        full = jnp.zeros((3,), dtype=sv.dtype)
        for idx, i in enumerate(active):
            full = full.at[i].set(sv[idx])
        return full

    def full2sv(full):
        if not active:
            return jnp.zeros((0,), dtype=full.dtype)
        return jnp.stack([full[i] for i in active])

    def unpack(x_flat):
        Tp = x_flat[:Nv]
        sv = x_flat[Nv:]
        return Tp, sv

    def pack(Tp, sv):
        return jnp.concatenate([Tp, sv])

    def grad_from_T(Tp, dgrad_bar_free):
        Tp_hat   = fft_(Tp)
        grad_hat = iq * Tp_hat[None, :]
        grad_hat = grad_hat.at[:, 0].set(Nv * dgrad_bar_free.astype(grad_hat.dtype))
        return ifft_vec(grad_hat)

    def A_op(x_flat):
        Tp, sv     = unpack(x_flat)
        grad_trial = grad_from_T(Tp, sv2full(sv))
        q_trial    = -jnp.einsum('ijm,jm->im', K_field, grad_trial)
        q_hat      = fft_vec(q_trial)
        div_flat   = ifft_(jnp.sum(iq * q_hat, axis=0))
        extra_out  = -full2sv(jnp.real(q_hat[:, 0]))
        return pack(div_flat, extra_out)

    grad0    = jnp.ones((3, Nv)) * (grad_bar * (1.0 - control_arr))[:, None]
    q0       = -jnp.einsum('ijm,jm->im', K_field, grad0)
    q0_hat   = fft_vec(q0)
    bb_div   = -ifft_(jnp.sum(iq * q0_hat, axis=0))
    fg       = jnp.zeros((3,), dtype=grad_bar.dtype) if flux_goal is None else flux_goal
    bb_extra = full2sv(jnp.real(q0_hat[:, 0])) - Nv * full2sv(fg)
    bb       = pack(bb_div, bb_extra)

    # k0 = xi.K0.xi vanishes at DC and Nyquist-zeroed points; the operator is
    # blind there too, so any regular value works.
    K0_ref  = jnp.mean(K_field, axis=-1) if K0 is None else K0
    k0_hat  = jnp.einsum('jm,jk,km->m', iq.imag, K0_ref, iq.imag)
    null_pt = jnp.all(iq.imag == 0.0, axis=0)
    k0_hat  = jnp.where(null_pt, 1.0, k0_hat)
    k0_inv  = 1.0 / k0_hat

    def M_T(r):
        return ifft_(k0_inv * fft_(r))

    if active:
        basis = jnp.eye(len(active), dtype=grad_bar.dtype)
        P_extra = jnp.stack([
            Nv * full2sv(jnp.einsum('ij,j->i', K0_ref, sv2full(basis[idx])))
            for idx in range(len(active))
        ], axis=1)

    def M(x_flat):
        Tp, sv = unpack(x_flat)
        z_sv = jnp.linalg.solve(P_extra, sv) if active else sv
        return pack(M_T(Tp), z_sv)

    x0 = jnp.zeros_like(bb)
    x_flat, status = cg_solve(A_op, bb, x0, toler_lin, maxiter, M=M)

    u_prime, sv_sol = unpack(x_flat)
    dgrad_bar_free  = sv2full(sv_sol)

    delta  = grad_from_T(u_prime, dgrad_bar_free)
    grad = grad0 + delta
    flux   = -jnp.einsum('ijm,jm->im', K_field, grad)
    grad_bar_out = grad_bar * (1.0 - control_arr) + dgrad_bar_free

    return grad, flux, u_prime, delta, grad_bar_out, status


class ScalarTransportSolver(EllipticSolver):
    """EllipticSolver for ``solve_scalar_transport``; mixed BC via ``control``."""

    def __init__(
        self,
        n:         tuple[int, ...],
        xi_flat:   jnp.ndarray,
        control:   tuple[int, int, int] | None = None,
        toler_lin: float = 1e-6,
        maxiter:   int = 1000,
        K0:        jnp.ndarray | None = None,
        n_devices: int | None = None,
    ):
        self.n = n
        self.xi_flat = xi_flat
        self.control = tuple(control) if control is not None else _ZERO_CONTROL_1D
        self.toler_lin = toler_lin
        self.maxiter = maxiter
        self.K0 = K0
        self.n_devices = n_devices

    def solve(
        self,
        K_field:   jnp.ndarray,
        grad_bar:  jnp.ndarray,
        flux_goal: jnp.ndarray | None = None,
    ) -> EllipticSolution:
        grad, flux, u_prime, delta, grad_bar_out, status = solve_scalar_transport(
            self.n, K_field, self.xi_flat, grad_bar, control=self.control, flux_goal=flux_goal,
            toler_lin=self.toler_lin, maxiter=self.maxiter, K0=self.K0, n_devices=self.n_devices,
        )
        return EllipticSolution(grad, flux, delta, grad_bar_out, status, potential=u_prime)
