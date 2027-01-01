"""
Scalar elliptic FFT-CG solves: the AT2 phase-field damage equation
(``solve_damage_helmholtz_cg``, scalar or per-voxel Gc) and steady-state
scalar transport homogenization -- heat conduction or Fickian diffusion
(``solve_scalar_transport``, ``ScalarTransportSolver``).
"""

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

from functools import partial
from math import prod

import jax
import jax.numpy as jnp

from fftjax.operators.green import nyquist_safe_xi
from fftjax.solvers.elliptic.base import EllipticSolver
from fftjax.solvers.krylov.cg import cg_solve
from fftjax.solvers.slabs import Slab, Spectral, run_on_slabs, single_slab
from fftjax.solvers.types import EllipticSolution, SolveStatus


def _damage_tol(r0: jnp.ndarray, toler_lin, r_abs, slab: Slab):
    """Relative CG tolerance that stops at toler_lin |r0| or at the absolute residual r_abs,
    whichever comes first (>= 1: no iteration)."""
    rs0 = jnp.vdot(r0, r0).real
    if slab.axis_name is not None:
        rs0 = jax.lax.psum(rs0, slab.axis_name)
    return jnp.maximum(toler_lin, r_abs / jnp.sqrt(jnp.maximum(rs0, 1e-300)))


@partial(jax.jit, static_argnames=("n", "maxiter_lin", "n_devices"))
def solve_damage_helmholtz_cg(
    H_field: jnp.ndarray,
    xi_flat: jnp.ndarray,
    n: tuple[int, ...],
    l0: float,
    Gc: float,
    d_prev: jnp.ndarray,
    toler_lin: float = 1e-4,
    maxiter_lin: int = 300,
    eta: float = 0.0,
    dt: float = 1.0,
    k: float | jnp.ndarray = 0.0,
    n_devices: int | None = None,
    d_floor: jnp.ndarray | None = None,
    x0: jnp.ndarray | None = None,
    toler_abs: float = 0.0,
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
    xi_flat  : (ndim, Nh) frequency grid
    n        : grid shape (static)
    l0       : length scale
    Gc       : scalar, or (Nv,) for the heterogeneous solve
    d_prev   : (Nv,) d_n, the last CONVERGED increment's damage: the viscous
               reference. In a staggered loop not the previous sweep's, or the
               viscous term vanishes at the fixed point. Default of d_floor, x0
    d_floor  : (Nv,) irreversibility floor (None = d_prev)
    x0       : (Nv,) CG initial guess (None = d_floor)
    toler_lin : CG tolerance relative to the initial residual |b - A x0|
    toler_abs : bound on the RMS damage error at which the CG also stops (0 = off).
                A >= min(Gc)/l0 + eta/dt, so |r| <= toler_abs (min(Gc)/l0 + eta/dt) sqrt(Nv)
                guarantees it. A warm start that is already this close costs no iteration;
                toler_lin alone then iterates on a residual that no longer matters
    maxiter_lin  : CG cap (static)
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
            H_field, xi_flat, n, l0, Gc, d_prev, toler_lin, maxiter_lin, eta, dt, k, n_devices,
            d_floor=d_floor, x0=x0, toler_abs=toler_abs,
        )
    floor = d_prev if d_floor is None else d_floor
    x0 = floor if x0 is None else x0
    xi_sq = jnp.sum(xi_flat ** 2, axis=0)   # |xi|^2 -- even power, no Nyquist issue
    eta_dt = eta / dt
    driving = 2.0 * (1.0 - k) * H_field   # -g'(d) psi+, its affine-in-d part folded into the mass term
    P_denom = Gc / l0 + eta_dt + jnp.mean(driving) + Gc * l0 * xi_sq
    r_abs = toler_abs * (Gc / l0 + eta_dt) * prod(n) ** 0.5

    def solve(driving, d_prev, floor, x0, P_denom, xi_sq, slab: Slab):
        def A_op(v):
            lap_v = slab.ifft(-xi_sq * slab.fft(v))
            return (Gc / l0 + eta_dt + driving) * v - Gc * l0 * lap_v

        def P_op(v):
            return slab.ifft(slab.fft(v) / P_denom)

        # Solved for the correction from x0, so toler_lin is relative to the
        # initial residual: relative to |b|, a crack's large H dominates |b|
        # and the warm start passes with the bulk unsolved.
        r0 = driving + eta_dt * d_prev - A_op(x0)
        delta, status = slab.cg(A_op, r0, jnp.zeros_like(r0), _damage_tol(r0, toler_lin, r_abs, slab),
                                maxiter_lin, M=P_op)
        return jnp.clip(jnp.maximum(floor, x0 + delta), 0.0, 1.0), status

    return run_on_slabs(solve, n, n_devices, (driving, d_prev, floor, x0, P_denom, xi_sq),
                        in_ndims=(1,) * 4 + (Spectral(1),) * 2, out_ndims=(1, None))


@partial(jax.jit, static_argnames=("n", "maxiter_lin", "n_devices"))
def _solve_damage_helmholtz_cg_het(
    H_field: jnp.ndarray,
    xi_flat: jnp.ndarray,
    n: tuple[int, ...],
    l0: float,
    Gc: jnp.ndarray,
    d_prev: jnp.ndarray,
    toler_lin: float = 1e-4,
    maxiter_lin: int = 300,
    eta: float = 0.0,
    dt: float = 1.0,
    k: float | jnp.ndarray = 0.0,
    n_devices: int | None = None,
    d_floor: jnp.ndarray | None = None,
    x0: jnp.ndarray | None = None,
    toler_abs: float = 0.0,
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
    iq = 1j * nyquist_safe_xi(xi_flat, n)   # (ndim, Nh) -- odd-power xi, needs Nyquist zeroing
    eta_dt = eta / dt
    driving = 2.0 * (1.0 - k) * H_field
    Gc0 = jnp.mean(Gc)
    xi_sq = jnp.sum(xi_flat ** 2, axis=0)
    P_denom = Gc0 / l0 + eta_dt + jnp.mean(driving) + Gc0 * l0 * xi_sq
    r_abs = toler_abs * (jnp.min(Gc) / l0 + eta_dt) * prod(n) ** 0.5

    def solve(iq, Gc, driving, d_prev, floor, x0, P_denom, slab: Slab):
        def div_Gc_grad(v):
            """div(Gc(x) grad v): gradient, real-space Gc multiply, divergence."""
            grad = slab.ifft(iq * slab.fft(v)[None, :])
            return slab.ifft(jnp.sum(iq * slab.fft(Gc[None, :] * grad), axis=0))

        def A_op(v):
            return (Gc / l0 + eta_dt + driving) * v - l0 * div_Gc_grad(v)

        def P_op(v):
            return slab.ifft(slab.fft(v) / P_denom)

        # Solved for the correction from x0, so toler_lin is relative to the
        # initial residual: relative to |b|, a crack's large H dominates |b|
        # and the warm start passes with the bulk unsolved.
        r0 = driving + eta_dt * d_prev - A_op(x0)
        delta, status = slab.cg(A_op, r0, jnp.zeros_like(r0), _damage_tol(r0, toler_lin, r_abs, slab),
                                maxiter_lin, M=P_op)
        return jnp.clip(jnp.maximum(floor, x0 + delta), 0.0, 1.0), status

    return run_on_slabs(solve, n, n_devices, (iq, Gc, driving, d_prev, floor, x0, P_denom),
                        in_ndims=(Spectral(2),) + (1,) * 5 + (Spectral(1),), out_ndims=(1, None))


@partial(jax.jit, static_argnames=("n", "maxiter_lin", "heterogeneous"))
def _bounded_damage_reduced_cg(driving, Gc, d_prev, eta_dt, l0, free, fixed, x0,
                               xi_flat, n, toler_lin, maxiter_lin, heterogeneous):
    """
    One active-set pass of solve_damage_helmholtz_bounded: CG on the reduced
    operator P A P + (I - P), P = diag(free) (SPD on the free voxels, identity
    on the held ones), preconditioned alike. Also returns the gradient A d - b
    that decides which held voxels to release.
    """
    fft_, ifft_ = single_slab(n).fft, single_slab(n).ifft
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

    def A(v: jnp.ndarray) -> jnp.ndarray:
        return (Gc / l0 + eta_dt + driving) * v - diffusion(v)

    P_denom = Gc0 / l0 + eta_dt + jnp.mean(driving) + Gc0 * l0 * xi_sq
    bb = driving + eta_dt * d_prev

    def A_red(v: jnp.ndarray) -> jnp.ndarray:
        return jnp.where(free, A(jnp.where(free, v, 0.0)), v)

    def M_red(v: jnp.ndarray) -> jnp.ndarray:
        return jnp.where(free, ifft_(fft_(jnp.where(free, v, 0.0)) / P_denom), v)

    rhs = jnp.where(free, bb - A(fixed), fixed)
    # Correction from x0, as in solve_damage_helmholtz_cg
    delta, status = cg_solve(A_red, rhs - A_red(x0), jnp.zeros_like(x0), toler_lin, maxiter_lin, M=M_red)
    d = x0 + delta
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
    toler_lin: float = 1e-4,
    maxiter_lin: int = 300,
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
    passes = 0
    while True:
        passes += 1
        free = ~(hi | lo)
        fixed = jnp.where(hi, upper, jnp.where(lo, lower, 0.0))
        d, grad, status = _bounded_damage_reduced_cg(
            driving, Gc_arg, d_prev, eta_dt, l0, free, fixed,
            jnp.where(free, d, fixed), xi_flat, n, toler_lin, maxiter_lin, heterogeneous)
        iterations = iterations + status.iterations
        new_hi = (hi & ((grad <= 0.0) | pinned)) | (free & (d > upper))
        new_lo = ((lo & (grad >= 0.0)) | (free & (d < lower))) & ~new_hi
        if bool(jnp.all(new_hi == hi)) and bool(jnp.all(new_lo == lo)):
            settled = True
            break
        hi, lo = new_hi, new_lo
        if passes >= max_active_iters:
            break
    return jnp.clip(d, lower, upper), SolveStatus(jnp.logical_and(status.converged, settled),
                                                  iterations, status.residual)


_ZERO_CONTROL_1D = (0, 0, 0)


@partial(jax.jit, static_argnames=("n", "control", "maxiter_lin", "n_devices"))
def solve_scalar_transport(
    n:          tuple[int, ...],
    K_field:    jnp.ndarray,
    xi_flat:    jnp.ndarray,
    grad_bar:   jnp.ndarray,
    control:    tuple[int, int, int] = _ZERO_CONTROL_1D,
    flux_goal:  jnp.ndarray | None = None,
    toler_lin:  float = 1e-6,
    maxiter_lin:    int = 1000,
    K0:         jnp.ndarray | None = None,
    n_devices: int | None = None,
    u0:         jnp.ndarray | None = None,
    grad_bar_free0: jnp.ndarray | None = None,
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
    xi_flat   : (3, Nh) frequencies
    grad_bar  : (3,) macroscopic gradient; flux-controlled entries ignored
    control   : (3,) static 0/1 mask, 1 = flux-controlled
    flux_goal : (3,) target flux, flux-controlled entries only (None = 0)
    toler_lin : CG relative tolerance
    maxiter_lin   : CG iteration cap (static)
    K0        : (3, 3) reference tensor for the preconditioner 1/(xi.K0.xi);
                default: voxel mean of K_field
    n_devices : device cap for domain decomposition (None = all)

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
    fg = jnp.zeros((3,), dtype=grad_bar.dtype) if flux_goal is None else flux_goal
    K0_ref = jnp.mean(K_field, axis=-1) if K0 is None else K0
    iq = 1j * nyquist_safe_xi(xi_flat, n)

    def sv2full(sv):
        full = jnp.zeros((3,), dtype=sv.dtype)
        for idx, i in enumerate(active):
            full = full.at[i].set(sv[idx])
        return full

    def full2sv(full):
        if not active:
            return jnp.zeros((0,), dtype=full.dtype)
        return jnp.stack([full[i] for i in active])

    P_extra = None
    if active:
        basis = jnp.eye(len(active), dtype=grad_bar.dtype)
        P_extra = jnp.stack([Nv * full2sv(K0_ref @ sv2full(basis[idx])) for idx in range(len(active))],
                            axis=1)

    # The DC bin is local index 0 on the device that holds it (slab.on_dc): the
    # macroscopic-gradient injection and readout are masked to it, and the
    # flux-controlled unknowns live only there (zeros elsewhere, kept by A, M and
    # the RHS), so the psum'd CG dot products count them once.
    # CG start (u0, grad_bar_free0): an earlier solve of a nearby problem, e.g. the
    # same load at a lower contrast; the stopping test stays |r| <= tol |b|.
    u_start = jnp.zeros((Nv,), dtype=grad_bar.dtype) if u0 is None else u0
    sv_start = full2sv(jnp.zeros((3,), dtype=grad_bar.dtype) if grad_bar_free0 is None
                       else control_arr * grad_bar_free0)

    # sv_start as an argument: it may come out of an earlier sharded solve, and a
    # captured array of another mesh context is rejected inside shard_map.
    def solve(K, iq, u_start, sv_start, slab: Slab):
        Nv_local = K.shape[-1]

        def unpack(x_flat):
            return x_flat[:Nv_local], x_flat[Nv_local:]

        def pack(Tp, sv):
            return jnp.concatenate([Tp, sv])

        def grad_from_T(Tp, dgrad_bar_free):
            grad_hat = iq * slab.fft(Tp)[None, :]
            dc = jnp.where(slab.on_dc, Nv * dgrad_bar_free.astype(grad_hat.dtype), grad_hat[:, 0])
            return slab.ifft(grad_hat.at[:, 0].set(dc))

        def A_op(x_flat):
            Tp, sv    = unpack(x_flat)
            q_hat     = slab.fft(-jnp.einsum('ijm,jm->im', K, grad_from_T(Tp, sv2full(sv))))
            div_flat  = slab.ifft(jnp.sum(iq * q_hat, axis=0))
            extra_out = jnp.where(slab.on_dc, -full2sv(jnp.real(q_hat[:, 0])), 0.0)
            return pack(div_flat, extra_out)

        grad0    = jnp.ones((3, Nv_local)) * (grad_bar * (1.0 - control_arr))[:, None]
        q0_hat   = slab.fft(-jnp.einsum('ijm,jm->im', K, grad0))
        bb_div   = -slab.ifft(jnp.sum(iq * q0_hat, axis=0))
        bb_extra = jnp.where(slab.on_dc, full2sv(jnp.real(q0_hat[:, 0])) - Nv * full2sv(fg), 0.0)
        bb       = pack(bb_div, bb_extra)

        # k0 = xi.K0.xi vanishes at DC and Nyquist-zeroed points; the operator is
        # blind there too, so any regular value works.
        k0_hat  = jnp.einsum('jm,jk,km->m', iq.imag, K0_ref, iq.imag)
        null_pt = jnp.all(iq.imag == 0.0, axis=0)
        k0_inv  = 1.0 / jnp.where(null_pt, 1.0, k0_hat)

        def M(x_flat):
            Tp, sv = unpack(x_flat)
            z_sv = sv if P_extra is None else jnp.linalg.solve(P_extra, sv)
            return pack(slab.ifft(k0_inv * slab.fft(Tp)), z_sv)

        x0 = pack(u_start.astype(bb.dtype), jnp.where(slab.on_dc, sv_start.astype(bb.dtype), 0.0))
        x_flat, status = slab.cg(A_op, bb, x0, toler_lin, maxiter_lin, M=M)
        u_prime, sv_sol = unpack(x_flat)
        dgrad_bar_free = sv2full(slab.psum(sv_sol))
        delta = grad_from_T(u_prime, dgrad_bar_free)
        grad = grad0 + delta
        flux = -jnp.einsum('ijm,jm->im', K, grad)
        grad_bar_out = grad_bar * (1.0 - control_arr) + dgrad_bar_free
        return grad, flux, u_prime, delta, grad_bar_out, status

    return run_on_slabs(solve, n, n_devices, (K_field, iq, u_start, sv_start),
                        in_ndims=(3, Spectral(2), 1, None),
                        out_ndims=(2, 2, 1, 2, None, None))


class ScalarTransportSolver(EllipticSolver):
    """EllipticSolver for ``solve_scalar_transport``; mixed BC via ``control``."""

    def __init__(
        self,
        n:         tuple[int, ...],
        xi_flat:   jnp.ndarray,
        control:   tuple[int, ...] | None = None,
        toler_lin: float = 1e-6,
        maxiter_lin:   int = 1000,
        K0:        jnp.ndarray | None = None,
        n_devices: int | None = None,
    ):
        self.n = n
        self.xi_flat = xi_flat
        self.control = tuple(control) if control is not None else _ZERO_CONTROL_1D
        self.toler_lin = toler_lin
        self.maxiter = maxiter_lin
        self.K0 = K0
        self.n_devices = n_devices

    def solve(  # pyright: ignore[reportIncompatibleMethodOverride] -- K_field: conductivity only
        self,
        K_field:   jnp.ndarray,
        grad_bar:  jnp.ndarray,
        flux_goal: jnp.ndarray | None = None,
        warm:      tuple[jnp.ndarray, jnp.ndarray] | None = None,
    ) -> EllipticSolution:
        """``warm``: (potential, grad_bar) of an earlier solve of a nearby problem, the CG start."""
        u0, free0 = (None, None) if warm is None else warm
        grad, flux, u_prime, delta, grad_bar_out, status = solve_scalar_transport(
            self.n, K_field, self.xi_flat, grad_bar, control=self.control, flux_goal=flux_goal,
            toler_lin=self.toler_lin, maxiter_lin=self.maxiter, K0=self.K0, n_devices=self.n_devices,
            u0=u0, grad_bar_free0=free0,
        )
        return EllipticSolution(grad, flux, delta, grad_bar_out, status, potential=u_prime)
