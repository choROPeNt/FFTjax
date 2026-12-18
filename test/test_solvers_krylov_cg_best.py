"""
solvers.krylov.cg.cg_solve_best: CG that returns its smallest-residual iterate
when it stops at the iteration cap unconverged.

1. Converging: same answer and iteration count as cg_solve.
2. Capped on an ill-conditioned SPD system: never worse than cg_solve's last
   iterate or than x0 = 0, and the caps where the last iterate is worse than
   x0 actually occur.
3. Breakdown (p.Ap = 0): returns the best finite iterate, not NaN.
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import sys
sys.path.insert(0, "src")

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fftjax.solvers.krylov.cg import cg_solve, cg_solve_best

jax.config.update("jax_enable_x64", True)


def spd(rng, nn, cond):
    """Dense SPD matrix with log-uniform spectrum over [1/cond, 1]."""
    q, _ = np.linalg.qr(rng.standard_normal((nn, nn)))
    lam = 10.0 ** np.linspace(-np.log10(cond), 0.0, nn)
    return jnp.asarray((q * lam) @ q.T)


def relres(A, b, x):
    return float(jnp.linalg.norm(b - A @ x) / jnp.linalg.norm(b))


@pytest.mark.parametrize("precondition", [False, True])
@pytest.mark.parametrize("nonzero_start", [False, True])
def test_converging_solve_equals_cg_solve(precondition, nonzero_start):
    rng = np.random.default_rng(0)
    A = spd(rng, 60, 1e3)
    b = jnp.asarray(rng.standard_normal(60))
    M = (lambda v: jnp.diag(1.0 / jnp.diag(A)) @ v) if precondition else None
    x0 = jnp.asarray(rng.standard_normal(60)) if nonzero_start else jnp.zeros(60)
    xa, ca = cg_solve(lambda v: A @ v, b, x0, 1e-10, 500, M=M)
    xb, cb = cg_solve_best(lambda v: A @ v, b, x0, 1e-10, 500, M=M)
    assert bool(ca.converged) and bool(cb.converged)
    assert int(ca.iterations) == int(cb.iterations)
    assert float(jnp.max(jnp.abs(xa - xb)) / jnp.max(jnp.abs(xa))) < 1e-12


def test_capped_solve_never_worse():
    rng = np.random.default_rng(1)
    A = spd(rng, 400, 1e10)
    b = jnp.asarray(rng.standard_normal(400))
    n_spike = n_strict = 0
    for cap in range(1, 121):
        x_last, c_last = cg_solve(lambda v: A @ v, b, jnp.zeros(400), 1e-12, cap)
        x_best, c_best = cg_solve_best(lambda v: A @ v, b, jnp.zeros(400), 1e-12, cap)
        r_last, r_best = relres(A, b, x_last), relres(A, b, x_best)
        assert not bool(c_last.converged) and not bool(c_best.converged)
        # 1e-9 slack: the best iterate is picked on the recursively updated
        # residual, the comparison here is on the true one
        assert r_best <= 1.0 + 1e-9, f"cap {cap}: best relres {r_best:.3e} > 1"
        assert r_best <= r_last * (1.0 + 1e-9), f"cap {cap}: best {r_best:.3e} > last {r_last:.3e}"
        n_spike += r_last > 1.0
        n_strict += r_best < 0.5 * r_last
    assert n_spike > 0, "vacuous: the last iterate never exceeded |b|"
    assert n_strict > 0


def test_breakdown_returns_finite_iterate():
    A = jnp.diag(jnp.asarray([0.0, 1.0, 2.0]))        # A b = 0 for the first search direction b
    b = jnp.asarray([1.0, 0.0, 0.0])
    x, c = cg_solve_best(lambda v: A @ v, b, jnp.zeros(3), 1e-10, 10)
    assert bool(jnp.all(jnp.isfinite(x))) and not bool(c.converged)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
