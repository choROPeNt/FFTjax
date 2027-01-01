"""
Transient scalar transport (heat conduction, Fickian diffusion) on a
periodic grid, one implicit (backward-Euler) step per call.

With u = grad_bar . x + u' (u' periodic) and flux = -K grad u,

    c du'/dt + div(flux) = s

becomes per step a Helmholtz-type solve

    (c/dt) u' - div(K grad u') = (c/dt) u'_prev + div(K grad_bar) + s,

symmetric positive definite for c > 0, so plain PCG with the Fourier-diagonal
preconditioner 1/(c0/dt + xi.K0.xi). Unlike the steady problem the mean of
u' is determined: it carries the stored quantity (int c u' changes only by
the source).

The right-hand side is projected off the Nyquist bins: the Nyquist-safe
gradient has no stiffness there, so whatever a sharp source or initial field
puts into those unresolved modes would only be stored, never diffused -- a
checkerboard growing linearly in time. With the projection P_N(c u') stays 0.
"""

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

from functools import partial
from math import prod

import jax
import jax.numpy as jnp

from fftjax.operators.green import nyquist_safe_xi
from fftjax.solvers.slabs import Slab, Spectral, run_on_slabs
from fftjax.solvers.types import EllipticSolution, SolveStatus


@partial(jax.jit, static_argnames=("n", "maxiter_lin", "n_devices"))
def solve_backward_euler_step(
    n:         tuple[int, ...],
    K_field:   jnp.ndarray,
    capacity:  jnp.ndarray,
    xi_flat:   jnp.ndarray,
    grad_bar:  jnp.ndarray,
    u_prev:    jnp.ndarray,
    dt:        float,
    source:    jnp.ndarray | float = 0.0,
    toler_lin: float = 1e-8,
    maxiter_lin:   int = 1000,
    n_devices: int | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, SolveStatus]:
    """
    One backward-Euler step of ``c du'/dt + div(-K grad u) = s``.

    Parameters
    ----------
    n         : grid shape (static)
    K_field   : (3, 3, Nv) conductivity or diffusivity
    capacity  : (Nv,) storage capacity c (rho c_p, or 1 for diffusion)
    xi_flat   : (3, Nh) frequencies
    grad_bar  : (3,) macroscopic gradient, constant over the step
    u_prev    : (Nv,) periodic part u' at the start of the step
    dt        : step size
    source    : (Nv,) or scalar volumetric source s
    toler_lin : CG relative tolerance
    maxiter_lin   : CG iteration cap (static)
    n_devices : device cap for domain decomposition (None = all)

    Returns
    -------
    u      : (Nv,) periodic part u' at the end of the step
    grad   : (3, Nv) gradient grad_bar + grad u'
    flux   : (3, Nv) flux -K grad
    delta  : (3, Nv) fluctuation gradient grad u'
    status : SolveStatus of the CG solve
    """
    Nv = prod(n)
    iq = 1j * nyquist_safe_xi(xi_flat, n)
    nyquist = jnp.any((iq.imag == 0.0) & (xi_flat != 0.0), axis=0)
    K0 = jnp.mean(K_field, axis=-1)
    c0 = jnp.mean(capacity)
    source = jnp.broadcast_to(jnp.asarray(source, dtype=u_prev.dtype), (Nv,))

    def step(K, cap, iq, nyquist, u_prev, source, slab: Slab):
        fft_, ifft_ = slab.fft, slab.ifft

        def grad_of(v):
            return ifft_(iq * fft_(v)[None, :])

        def div_of(q):
            return ifft_(jnp.sum(iq * fft_(q), axis=0))

        def flux_of(g):
            return -jnp.einsum('ijm,jm->im', K, g)

        c_dt = cap / dt

        def A_op(v):
            return c_dt * v + div_of(flux_of(grad_of(v)))

        grad0 = jnp.broadcast_to(grad_bar[:, None], (3, u_prev.shape[-1]))
        b = c_dt * u_prev - div_of(flux_of(grad0)) + source
        b = ifft_(jnp.where(nyquist, 0.0, fft_(b)))

        k0_hat = jnp.einsum('jm,jk,km->m', iq.imag, K0, iq.imag)
        inv_hat = 1.0 / (c0 / dt + k0_hat)

        def M(r):
            return ifft_(inv_hat * fft_(r))

        u, status = slab.cg(A_op, b, u_prev, toler_lin, maxiter_lin, M=M)
        delta = grad_of(u)
        grad = grad0 + delta
        return u, grad, flux_of(grad), delta, status

    args = (K_field, capacity, iq, nyquist, u_prev, source)
    return run_on_slabs(step, n, n_devices, args,
                        in_ndims=(3, 1, Spectral(2), Spectral(1), 1, 1), out_ndims=(1, 2, 2, 2, None))


@partial(jax.jit, static_argnames=("n", "n_devices"))
def gradient_and_flux(
    n:         tuple[int, ...],
    K_field:   jnp.ndarray,
    xi_flat:   jnp.ndarray,
    grad_bar:  jnp.ndarray,
    u:         jnp.ndarray,
    n_devices: int | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """``(grad_bar + grad u', -K grad, grad u')`` of a given state u', no solve."""
    iq = 1j * nyquist_safe_xi(xi_flat, n)

    def fields(K, iq, u, slab: Slab):
        delta = slab.ifft(iq * slab.fft(u)[None, :])
        grad = grad_bar[:, None] + delta
        return grad, -jnp.einsum('ijm,jm->im', K, grad), delta

    return run_on_slabs(fields, n, n_devices, (K_field, iq, u), in_ndims=(3, Spectral(2), 1),
                        out_ndims=(2, 2, 2))


class BackwardEulerScalarSolver:
    """
    ``solve_backward_euler_step`` with the grid, tolerances and material
    fields fixed; ``step`` returns an EllipticSolution whose ``potential``
    is u' at the end of the step.
    """

    def __init__(
        self,
        n:         tuple[int, ...],
        xi_flat:   jnp.ndarray,
        K_field:   jnp.ndarray,
        capacity:  jnp.ndarray,
        toler_lin: float = 1e-8,
        maxiter_lin:   int = 1000,
        n_devices: int | None = None,
    ):
        self.n = n
        self.xi_flat = xi_flat
        self.K_field = K_field
        self.capacity = capacity
        self.toler_lin = toler_lin
        self.maxiter = maxiter_lin
        self.n_devices = n_devices

    def step(
        self,
        grad_bar: jnp.ndarray,
        u_prev:   jnp.ndarray,
        dt:       float,
        source:   jnp.ndarray | float = 0.0,
    ) -> EllipticSolution:
        u, grad, flux, delta, status = solve_backward_euler_step(
            self.n, self.K_field, self.capacity, self.xi_flat, grad_bar, u_prev, dt, source,
            toler_lin=self.toler_lin, maxiter_lin=self.maxiter, n_devices=self.n_devices,
        )
        return EllipticSolution(grad, flux, delta, grad_bar, status, potential=u)

    def state(self, grad_bar: jnp.ndarray, u: jnp.ndarray) -> EllipticSolution:
        """A given state u' (e.g. the initial one) as an EllipticSolution, no solve."""
        grad, flux, delta = gradient_and_flux(self.n, self.K_field, self.xi_flat, grad_bar, u,
                                              n_devices=self.n_devices)
        return EllipticSolution(grad, flux, delta, grad_bar,
                                SolveStatus(jnp.array(True), 0, 0.0), potential=u)
