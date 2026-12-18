"""
Displacement-based Newton-CG elastic solve with mixed strain/stress BC.

Solves for the periodic displacement fluctuation with the true tangent
``C_field`` (no reference medium). The macroscopic strain of stress-controlled
directions is solved jointly, carried in the zero-frequency mode of the strain.
"""

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

from typing import Any, Tuple, final
from functools import partial
from math import prod

import jax.numpy as jnp
from jax import jit, lax
from jax.sharding import PartitionSpec as P

from fftjax.materialmodels.stiffness import StiffnessField, as_stiffness
from fftjax.operators.fft_distributed import (
    AXIS, choose_device_count, pfft3d_flat, pifft3d_flat, shard_x_slabs, x_slab_shard_map, x_slab_spec,
)
from fftjax.operators.green import nyquist_safe_xi
from fftjax.solvers.elliptic.base import EllipticSolver
from fftjax.solvers.elliptic.vector.mixed_bc import (
    _ZERO_CONTROL, _active_pairs, macro_block_preconditioner, sv2sm as _sv2sm, sm2sv as _sm2sv,
)
from fftjax.solvers.krylov.cg import cg_solve, cg_solve_pmap
from fftjax.solvers.types import EllipticSolution, SolveStatus


def solve_displacement_based(
    n:           Tuple,
    C_field:     StiffnessField | jnp.ndarray,
    xi_flat:     jnp.ndarray,
    eps_bar:     jnp.ndarray,
    control:     Tuple[Tuple[int, ...], ...],
    stress_goal: jnp.ndarray,
    toler_lin:   float = 1e-4,
    maxiter_lin:     int = 1000,
    C0:          jnp.ndarray | None = None,
    n_devices: int | None = None,
    u0:          jnp.ndarray | None = None,
    eps_bar_free0: jnp.ndarray | None = None,
    return_u:    bool = False,
) -> Tuple[Any, ...]:
    """
    Displacement-based solve; shards the whole CG across devices when more than one is available.

    Parameters
    ----------
    n           : grid shape (static)
    C_field     : StiffnessField or (3, 3, 3, 3, Nv) tangent stiffness
    xi_flat     : (3, Nv) frequencies (operators.green.build_freq_grid)
    eps_bar     : (3, 3) macroscopic strain; stress-controlled entries ignored
    control     : (3, 3) static 0/1 mask, 1 = stress-controlled
    stress_goal : (3, 3) target stress, stress-controlled entries only
    toler_lin   : CG relative tolerance
    maxiter_lin     : CG iteration cap (static)
    C0          : (3, 3, 3, 3) reference stiffness for the preconditioner
                  (xi.C0.xi)^-1; default: voxel mean of C_field
    n_devices   : device cap for domain decomposition (None = all)
    u0, eps_bar_free0 : CG start: (3, Nv) displacement fluctuation and (3, 3)
                  stress-controlled mean strains of an earlier solve of a nearby
                  problem (None = 0); the stopping test stays |r| <= tol |b|
    return_u    : also return the (3, Nv) displacement fluctuation, last

    Returns
    -------
    eps, sigma, delta : (3, 3, Nv) strain, stress, strain correction
    eps_bar_out       : (3, 3) macroscopic strain, stress-controlled entries solved
    status            : SolveStatus of the CG solve
    """
    C = as_stiffness(C_field)
    Nv_all = prod(n)
    u0 = jnp.zeros((3, Nv_all)) if u0 is None else u0
    free0 = jnp.zeros((3, 3)) if eps_bar_free0 is None else jnp.asarray(eps_bar_free0)
    resolved_n_devices = choose_device_count(n, n_devices)
    if resolved_n_devices > 1:
        # Mean of the unsplit field, before sharding: inside the sharded jit it is
        # a GSPMD all-reduce independent of the first FFT all-to-all, and XLA CPU
        # may run the two in a different order per device -> rendezvous deadlock
        # (40 s timeout) on virtual CPU devices with few threads.
        if C0 is None:
            C0 = C.mean()
        out = _solve_displacement_based_sharded(
            n, C.shard(resolved_n_devices), shard_x_slabs(xi_flat, resolved_n_devices),
            eps_bar, control, stress_goal, toler_lin, maxiter_lin, C0, resolved_n_devices,
            shard_x_slabs(u0, resolved_n_devices), free0,
        )
    else:
        out = _solve_displacement_based_local(
            n, C, xi_flat, eps_bar, control, stress_goal, toler_lin, maxiter_lin, C0, u0, free0,
        )
    return out if return_u else out[:5]


@partial(jit, static_argnames=("n", "control", "maxiter_lin"))
def _solve_displacement_based_local(n, C_field, xi_flat, eps_bar, control, stress_goal,
                                    toler_lin, maxiter_lin, C0, u0, free0):
    """Single-device body of ``solve_displacement_based``."""
    Nv = prod(n)
    pairs = _active_pairs(control)
    control_arr = jnp.asarray(control, dtype=eps_bar.dtype)
    sv2sm = partial(_sv2sm, pairs=pairs)
    sm2sv = partial(_sm2sv, pairs=pairs)

    iq = 1j * nyquist_safe_xi(xi_flat, n)

    def fft_(x):
        s = x.shape
        return jnp.fft.fftn(x.reshape(s[:-1] + n), axes=(-3, -2, -1)).reshape(s)

    def ifft_(x):
        s = x.shape
        return jnp.fft.ifftn(x.reshape(s[:-1] + n), axes=(-3, -2, -1)).real.reshape(s)

    def unpack(x_flat):
        du = x_flat[: 3 * Nv].reshape(3, Nv)
        sv = x_flat[3 * Nv:]
        return du, sv

    def pack(du, sv):
        return jnp.concatenate([du.reshape(-1), sv])

    def strain_from_u(du, deps_bar_free):
        du_hat   = fft_(du)
        grad_hat = jnp.einsum("im,jm->ijm", du_hat, iq)
        eps_hat  = 0.5 * (grad_hat + jnp.transpose(grad_hat, (1, 0, 2)))
        eps_hat  = eps_hat.at[:, :, 0].set(Nv * deps_bar_free.astype(eps_hat.dtype))
        return ifft_(eps_hat)

    def A_op(x_flat):
        du, sv        = unpack(x_flat)
        eps_trial     = strain_from_u(du, sv2sm(sv))
        sigma_trial   = C_field.apply(eps_trial)
        sigma_hat     = fft_(sigma_trial)
        div_flat      = ifft_(jnp.einsum("ijm,jm->im", sigma_hat, iq))
        extra_out     = -sm2sv(jnp.real(sigma_hat[:, :, 0]))
        return pack(div_flat, extra_out)

    eps0      = jnp.ones((3, 3, Nv)) * (eps_bar * (1.0 - control_arr))[:, :, None]
    sigma0    = C_field.apply(eps0)
    sigma0_hat = fft_(sigma0)
    bb_div    = -ifft_(jnp.einsum("ijm,jm->im", sigma0_hat, iq))
    bb_extra  = sm2sv(jnp.real(sigma0_hat[:, :, 0])) - Nv * sm2sv(stress_goal)
    bb        = pack(bb_div, bb_extra)

    # K0 = xi.C0.xi is singular where all (Nyquist-zeroed) xi vanish; the
    # operator is blind there too (a translation gauge), so any regular value works.
    C0_ref  = C_field.mean() if C0 is None else C0
    K0_hat  = jnp.einsum("jm,ijkl,lm->ikm", iq.imag, C0_ref, iq.imag)
    null_pt = jnp.all(iq.imag == 0.0, axis=0)
    K0_hat  = jnp.where(null_pt[None, None, :], jnp.eye(3)[:, :, None], K0_hat)
    K0_inv  = jnp.moveaxis(jnp.linalg.inv(jnp.moveaxis(K0_hat, -1, 0)), 0, -1)

    def M_du(r_du):
        r_hat = fft_(r_du)
        z_hat = jnp.einsum("ikm,km->im", K0_inv, r_hat)
        return ifft_(z_hat)

    # "extra" block: self-coupling of the macroscopic-strain unknowns,
    # approximated with the same reference stiffness. POSITIVE definite, like
    # the displacement block above, against the negative semidefinite A_op --
    # see macro_block_preconditioner for why its sign is not A_op's.
    P_extra = macro_block_preconditioner(C0_ref, pairs, Nv, eps_bar.dtype) if pairs else None

    def M(x_flat):
        du, sv = unpack(x_flat)
        z_sv = sv if P_extra is None else jnp.linalg.solve(P_extra, sv)
        return pack(M_du(du), z_sv)

    # The free strains as sv2sm writes them (sm2sv is its adjoint and doubles the shears).
    sv0 = jnp.stack([free0[i, j] for i, j in pairs]).astype(bb.dtype) if pairs else bb[:0]
    x0 = pack(u0.astype(bb.dtype), sv0)
    x_flat, status = cg_solve(A_op, bb, x0, toler_lin, maxiter_lin, M=M)

    du_sol, sv_sol = unpack(x_flat)
    deps_bar_free  = sv2sm(sv_sol)

    delta = strain_from_u(du_sol, deps_bar_free)
    eps   = eps0 + delta
    sigma = C_field.apply(eps)
    eps_bar_out = eps_bar * (1.0 - control_arr) + deps_bar_free

    return eps, sigma, delta, eps_bar_out, status, du_sol


@partial(jit, static_argnames=("n", "control", "maxiter_lin", "n_devices"))
def _solve_displacement_based_sharded(n, C_field, xi_flat, eps_bar, control, stress_goal,
                                      toler_lin, maxiter_lin, C0, n_devices, u0, free0):
    """
    ``n_devices > 1`` body of ``solve_displacement_based``, all under one ``shard_map``.

    The DC bin is local index 0 on device 0, so the macroscopic-strain
    injection and readout are masked to that device. The mean-strain unknowns
    also live only on device 0 (zeros elsewhere, kept by A, M and the RHS), so
    the psum'd CG dot products count them once.
    """
    Nv = prod(n)
    n_local = (n[0] // n_devices, n[1], n[2])
    pairs = _active_pairs(control)
    control_arr = jnp.asarray(control, dtype=eps_bar.dtype)
    sv2sm = partial(_sv2sm, pairs=pairs)
    sm2sv = partial(_sm2sv, pairs=pairs)

    xi_safe = nyquist_safe_xi(xi_flat, n)
    C0_ref = C_field.mean() if C0 is None else C0

    def solve_local(C_local, xi_local, C0_ref, u0_local, free0):
        Nv_local = prod(n_local)
        on_dc = lax.axis_index(AXIS) == 0
        iq = 1j * xi_local

        def fft_(x):
            return pfft3d_flat(x, n_local, AXIS)

        def ifft_(x):
            return pifft3d_flat(x, n_local, AXIS)

        def unpack(x_flat):
            return x_flat[: 3 * Nv_local].reshape(3, Nv_local), x_flat[3 * Nv_local:]

        def pack(du, sv):
            return jnp.concatenate([du.reshape(-1), sv])

        def strain_from_u(du, deps_bar_free):
            du_hat   = fft_(du)
            grad_hat = jnp.einsum("im,jm->ijm", du_hat, iq)
            eps_hat  = 0.5 * (grad_hat + jnp.transpose(grad_hat, (1, 0, 2)))
            dc = jnp.where(on_dc, Nv * deps_bar_free.astype(eps_hat.dtype), eps_hat[:, :, 0])
            return ifft_(eps_hat.at[:, :, 0].set(dc))

        def A_op(x_flat):
            du, sv      = unpack(x_flat)
            eps_trial   = strain_from_u(du, sv2sm(sv))
            sigma_trial = C_local.apply(eps_trial)
            sigma_hat   = fft_(sigma_trial)
            div_flat    = ifft_(jnp.einsum("ijm,jm->im", sigma_hat, iq))
            extra_out   = jnp.where(on_dc, -sm2sv(jnp.real(sigma_hat[:, :, 0])), 0.0)
            return pack(div_flat, extra_out)

        eps0       = jnp.ones((3, 3, Nv_local)) * (eps_bar * (1.0 - control_arr))[:, :, None]
        sigma0_hat = fft_(C_local.apply(eps0))
        bb_div     = -ifft_(jnp.einsum("ijm,jm->im", sigma0_hat, iq))
        bb_extra   = jnp.where(
            on_dc, sm2sv(jnp.real(sigma0_hat[:, :, 0])) - Nv * sm2sv(stress_goal), 0.0)
        bb         = pack(bb_div, bb_extra)

        K0_hat  = jnp.einsum("jm,ijkl,lm->ikm", xi_local, C0_ref, xi_local)
        null_pt = jnp.all(xi_local == 0.0, axis=0)
        K0_hat  = jnp.where(null_pt[None, None, :], jnp.eye(3)[:, :, None], K0_hat)
        K0_inv  = jnp.moveaxis(jnp.linalg.inv(jnp.moveaxis(K0_hat, -1, 0)), 0, -1)

        P_extra = macro_block_preconditioner(C0_ref, pairs, Nv, eps_bar.dtype) if pairs else None

        def M(x_flat):
            du, sv = unpack(x_flat)
            z_sv = sv if P_extra is None else jnp.linalg.solve(P_extra, sv)
            z_du = ifft_(jnp.einsum("ikm,km->im", K0_inv, fft_(du)))
            return pack(z_du, z_sv)

        sv0 = jnp.stack([free0[i, j] for i, j in pairs]).astype(bb.dtype) if pairs else bb[:0]
        x0 = pack(u0_local.astype(bb.dtype), jnp.where(on_dc, sv0, 0.0))
        x_flat, status = cg_solve_pmap(A_op, bb, x0, toler_lin, maxiter_lin, axis_name=AXIS, M=M)

        du_sol, sv_sol = unpack(x_flat)
        deps_bar_free = sv2sm(lax.psum(sv_sol, AXIS))
        delta = strain_from_u(du_sol, deps_bar_free)
        eps   = eps0 + delta
        sigma = C_local.apply(eps)
        eps_bar_out = eps_bar * (1.0 - control_arr) + deps_bar_free
        return eps, sigma, delta, eps_bar_out, status, du_sol

    return x_slab_shard_map(
        solve_local, n_devices,
        in_specs=(C_field.partition_spec(), x_slab_spec(2), P(), x_slab_spec(2), P()),
        out_specs=(x_slab_spec(3), x_slab_spec(3), x_slab_spec(3), P(), P(), x_slab_spec(2)),
    )(C_field, xi_safe, C0_ref, u0, free0)


@final
class DisplacementBasedSolver(EllipticSolver):
    """EllipticSolver for ``solve_displacement_based``; mixed BC via ``control``."""

    def __init__(
        self,
        n:           Tuple[int, ...],
        xi_flat:     jnp.ndarray,
        control:     Tuple[Tuple[int, ...], ...] | None = None,
        toler_lin:   float = 1e-4,
        maxiter_lin:     int = 1000,
        C0:          jnp.ndarray | None = None,
        n_devices: int | None = None,
    ):
        self.n = n
        self.xi_flat = xi_flat
        self.control = control if control is not None else _ZERO_CONTROL
        self.toler_lin = toler_lin
        self.maxiter = maxiter_lin
        self.C0 = C0
        self.n_devices = n_devices

    def solve(
        self,
        K_field:   StiffnessField | jnp.ndarray,
        grad_bar:  jnp.ndarray,
        flux_goal: jnp.ndarray | None = None,
        warm:      Tuple[jnp.ndarray, jnp.ndarray] | None = None,
    ) -> EllipticSolution:
        """``warm``: (potential, grad_bar) of an earlier solve of a nearby problem,
        the CG start (displacement fluctuation and stress-controlled mean strains)."""
        sg = jnp.zeros((3, 3)) if flux_goal is None else flux_goal
        u0, free0 = (None, None) if warm is None else warm
        if free0 is not None:
            free0 = jnp.asarray(self.control, dtype=free0.dtype) * free0
        eps, sigma, delta, eps_bar_out, status, u = solve_displacement_based(
            self.n, K_field, self.xi_flat, grad_bar, self.control, sg,
            toler_lin=self.toler_lin, maxiter_lin=self.maxiter, C0=self.C0,
            n_devices=self.n_devices, u0=u0, eps_bar_free0=free0, return_u=True,
        )
        # The displacement only for a caller that chains solves (it is 3 Nv more to hold).
        return EllipticSolution(eps, sigma, delta, eps_bar_out, status,
                                potential=None if warm is None else u)
