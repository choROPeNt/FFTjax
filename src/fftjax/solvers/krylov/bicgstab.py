"""
BiCGSTAB for non-symmetric systems (non-associated plasticity tangents). Returns
``(x, SolveStatus)`` like the CG drivers; ``iterations`` counts BiCGSTAB steps,
two matvecs each.
"""

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

import jax
import jax.numpy as jnp

from fftjax.solvers.types import SolveStatus


def _vdot(u, v):
    return jnp.vdot(u, v, precision=jax.lax.Precision.HIGHEST).real


def _safe(d):
    return jnp.where(d != 0.0, d, 1.0)


def _bicgstab(A, b, x0, tol, maxiter, M, dot):
    # Right preconditioning: r stays the true residual, so tol is in b's units
    # (JAX's left-preconditioned gmres mixes units, see displacement_based_nonlinear).
    M_op = (lambda x: x) if M is None else M
    bb = dot(b, b)
    atol2 = jnp.square(tol) * bb
    r0 = b - A(x0)
    zero = jnp.zeros_like(b)
    one = jnp.ones((), bb.dtype)

    def cond_fun(state):
        _, r, *_, i, broken = state
        return (dot(r, r) > atol2) & (i < maxiter) & ~broken

    def body_fun(state):
        x, r, rhat, p, v, rho, alpha, omega, i, _ = state
        rho_new = dot(rhat, r)
        p = r + (rho_new / _safe(rho)) * (alpha / _safe(omega)) * (p - omega * v)
        phat = M_op(p)
        v = A(phat)
        alpha = rho_new / _safe(dot(rhat, v))
        s = r - alpha * v
        s_done = dot(s, s) <= atol2
        shat = M_op(s)
        t = A(shat)
        tt = dot(t, t)
        omega = jnp.where(s_done, 0.0, dot(t, s) / _safe(tt))
        x = x + alpha * phat + omega * shat
        r = s - omega * t
        # rho = 0 (rhat orthogonal to r) or omega = 0 short of convergence: the
        # recurrence cannot continue; stop with the current iterate.
        broken = ~s_done & ((rho_new == 0.0) | (omega == 0.0) | (tt == 0.0))
        return (x, r, rhat, p, v, rho_new, alpha, omega, i + 1, broken)

    init = (x0, r0, r0, zero, zero, one, one, one, 0, False)
    x_f, *_, n_iter, _ = jax.lax.while_loop(cond_fun, body_fun, init)

    r_f = b - A(x_f)
    rr_f = dot(r_f, r_f)
    residual = jnp.sqrt(rr_f / jnp.where(bb > 0.0, bb, 1.0))
    return x_f, SolveStatus(rr_f <= atol2, n_iter, residual)


def bicgstab_solve(A, b, x0, tol, maxiter, M=None, axis_name=None):
    """
    Right-preconditioned BiCGSTAB with early exit, differentiated implicitly
    (``custom_linear_solve``; the transpose solve is BiCGSTAB on A^T with M
    assumed symmetric, true for the reference-medium Green preconditioner).

    ``axis_name``: psum the inner products over it (inside ``shard_map``).
    Like ``cg_solve``, the implicit gradient is unreliable on singular A.
    """
    dot = _vdot if axis_name is None else (lambda u, v: jax.lax.psum(_vdot(u, v), axis_name))

    def solve(matvec, rhs):
        return _bicgstab(matvec, rhs, x0, tol, maxiter, M, dot)

    def transpose_solve(matvec_t, rhs):
        return _bicgstab(matvec_t, rhs, jnp.zeros_like(rhs), tol, maxiter, M, dot)

    return jax.lax.custom_linear_solve(A, b, solve, transpose_solve=transpose_solve, has_aux=True)
