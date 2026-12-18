"""
Conjugate-gradient drivers shared by every solver. Each returns
``(x, SolveStatus)``: converged flag, iterations run, relative residual.
"""

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

import jax
import jax.numpy as jnp

from fftjax.solvers.types import SolveStatus


def _pcg(A, b, x0, tol, maxiter, M, dot):
    """
    Early-exit PCG ``while_loop`` over the inner product ``dot``, step for
    step ``jax.scipy.sparse.linalg.cg`` (squared-norm stopping test). The exit
    status uses a fresh residual ``|b - A x| / |b|``.
    """
    M_op = (lambda x: x) if M is None else M
    bb = dot(b, b)
    atol2 = jnp.square(tol) * bb

    r0 = b - A(x0)
    z0 = M_op(r0)
    rz0 = dot(r0, z0)

    # The state holds the residual VECTOR r; cond_fun recomputes its norm.
    # Storing a scalar norm in that slot silently corrupted r_new before.
    def cond_fun(state):
        _, r, _, rz, i = state
        rr = rz if M is None else dot(r, r)
        return (rr > atol2) & (i < maxiter)

    def body_fun(state):
        x, r, p, rz, i = state
        Ap = A(p)
        alpha = rz / dot(p, Ap)
        x_new = x + alpha * p
        r_new = r - alpha * Ap
        z_new = M_op(r_new)
        rz_new = dot(r_new, z_new)
        p_new = z_new + (rz_new / rz) * p
        return (x_new, r_new, p_new, rz_new, i + 1)

    x_f, _, _, _, n_iter = jax.lax.while_loop(cond_fun, body_fun, (x0, r0, z0, rz0, 0))

    r_f = b - A(x_f)
    rr_f = dot(r_f, r_f)
    residual = jnp.sqrt(rr_f / jnp.where(bb > 0.0, bb, 1.0))
    return x_f, SolveStatus(rr_f <= atol2, n_iter, residual)


def _vdot(u, v):
    return jnp.vdot(u, v, precision=jax.lax.Precision.HIGHEST)


def cg_solve(A, b, x0, tol, maxiter, M=None):
    """
    Preconditioned CG with early exit, differentiated like
    ``jax.scipy.sparse.linalg.cg``: implicitly, assuming A symmetric.

    That reverse-mode gradient is silently wrong on this project's singular
    operators; use ``cg_solve_scan`` for ``jax.grad``.
    """
    def solve(matvec, rhs):
        return _pcg(matvec, rhs, x0, tol, maxiter, M, _vdot)

    return jax.lax.custom_linear_solve(A, b, solve, symmetric=True, has_aux=True)


def cg_solve_best(A, b, x0, tol, maxiter, M=None, axis_name=None):
    """
    ``cg_solve`` returning, when capped unconverged, the smallest-residual
    iterate instead of the last. CG's residual is far from monotone on an
    ill-conditioned system (a cracked DP Newton correction exceeds |b| in 10-20
    of the first 500 iterations; CODE_REVIEW.md R4), and a correction with
    relres >= 1 is worse than none; the best iterate never is. Same iteration
    and stopping test as jax.scipy cg, so a converging solve is unchanged; a
    breakdown returns the best finite iterate. Not reverse-differentiable.
    ``axis_name``: psum the inner products over it (inside ``shard_map``).

    Returns
    -------
    x      : solution, or the best iterate if capped
    status : SolveStatus of the returned x
    """
    M_op = (lambda v: v) if M is None else M
    dot = ((lambda u, v: _vdot(u, v).real) if axis_name is None
           else (lambda u, v: jax.lax.psum(_vdot(u, v).real, axis_name)))
    atol2 = jnp.square(tol) * dot(b, b)

    r0 = b - A(x0)
    z0 = M_op(r0)
    gamma0 = dot(r0, z0)
    rs0 = dot(r0, r0)

    def cond_fun(v):
        _, _, _, _, k, rs, _, _ = v
        return (rs > atol2) & (k < maxiter)

    def body_fun(v):
        x, r, gamma, p, k, _, x_best, rs_best = v
        Ap = A(p)
        alpha = gamma / dot(p, Ap)
        x_new = x + alpha * p
        r_new = r - alpha * Ap
        z_new = M_op(r_new)
        gamma_new = dot(r_new, z_new)
        p_new = z_new + (gamma_new / gamma) * p
        rs_new = dot(r_new, r_new)
        better = rs_new < rs_best            # False for NaN: a breakdown never wins
        return (x_new, r_new, gamma_new, p_new, k + 1, rs_new,
                jnp.where(better, x_new, x_best), jnp.where(better, rs_new, rs_best))

    init = (x0, r0, gamma0, z0, 0, rs0, x0, rs0)
    x_last, _, _, _, n_iter, rs_last, x_best, _ = jax.lax.while_loop(cond_fun, body_fun, init)
    x = jnp.where(rs_last <= atol2, x_last, x_best)
    r = b - A(x)
    r_norm = jnp.sqrt(dot(r, r))
    b_norm = jnp.sqrt(dot(b, b))
    return x, SolveStatus(r_norm <= tol * b_norm, n_iter, r_norm / jnp.where(b_norm > 0.0, b_norm, 1.0))


def cg_solve_diff(A, b, x0, tol, maxiter, M=None):
    """
    ``cg_solve`` with implicit differentiation (``jax.lax.custom_linear_solve``).

    Unsafe for every solver here: their operators are exactly singular (the
    DC mode, rigid-body translation), so the adjoint solve divides by a
    near-zero pivot and the gradient is wrong by orders of magnitude. Kept for
    non-singular operators; unlike ``cg_solve`` it does not assume A
    symmetric. Use ``cg_solve_scan`` instead. The status is the forward solve's.
    """
    def solve(matvec, rhs):
        return _pcg(matvec, rhs, x0, tol, maxiter, M, _vdot)

    return jax.lax.custom_linear_solve(A, b, solve, transpose_solve=solve, has_aux=True)


def cg_solve_scan(A, b, x0, tol, maxiter, M=None):
    """
    Differentiable preconditioned CG over a fixed-length ``lax.scan``.

    Autodiff follows the executed iterations, so the singular operators here
    are safe. Always runs ``maxiter`` steps (frozen once converged): slower
    than ``cg_solve``. The status counts the unfrozen steps and uses the
    recurrence residual.
    """
    M_op = (lambda x: x) if M is None else M
    b_norm = jnp.linalg.norm(b)
    atol = tol * b_norm

    r0 = b - A(x0)
    z0 = M_op(r0)
    p0 = z0
    rz0 = jnp.dot(r0, z0)
    conv0 = jnp.linalg.norm(r0) <= atol

    def step(state, _):
        x, r, p, rz, conv, n = state
        conv_before = conv

        Ap = A(p)
        pAp = jnp.dot(p, Ap)
        alpha = rz / jnp.asarray(jnp.where(pAp != 0.0, pAp, 1.0))
        x_new = x + alpha * p
        r_new = r - alpha * Ap
        z_new = M_op(r_new)
        rz_new = jnp.dot(r_new, z_new)
        beta = rz_new / jnp.asarray(jnp.where(rz != 0.0, rz, 1.0))
        p_new = z_new + beta * p
        conv_new = jnp.linalg.norm(r_new) <= atol

        x_out = jnp.where(conv_before, x, x_new)
        r_out = jnp.where(conv_before, r, r_new)
        p_out = jnp.where(conv_before, p, p_new)
        rz_out = jnp.where(conv_before, rz, rz_new)
        conv_out = conv_before | conv_new
        return (x_out, r_out, p_out, rz_out, conv_out, n + (~conv_before).astype(jnp.int32)), None

    init = (x0, r0, p0, rz0, conv0, jnp.int32(0))
    (x_f, r_f, _, _, converged, n_iter), _ = jax.lax.scan(step, init, xs=None, length=maxiter)
    residual = jnp.linalg.norm(r_f) / jnp.where(b_norm > 0.0, b_norm, 1.0)
    return x_f, SolveStatus(converged, n_iter, residual)


def cg_solve_pmap(A, b, x0, tol, maxiter, axis_name, M=None):
    """
    ``cg_solve`` on device-local shards, inside ``pmap``/``shard_map``.

    Dot products and norms are ``psum``-reduced over ``axis_name``, so every
    device takes identical steps, returns the same status, and no full vector
    is ever gathered.
    """
    return _pcg(A, b, x0, tol, maxiter, M,
                lambda u, v: jax.lax.psum(_vdot(u, v), axis_name))
