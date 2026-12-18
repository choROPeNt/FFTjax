"""
solvers.batch.run_batched and problems.elastic.solve_elastic_batch.

1. batch_layout: fewest devices for the minimal number of rounds.
2. run_batched equals a Python loop, with padding (5 members on 3 devices)
   and on one device; shared arguments reach every member.
3. solve_elastic_batch (displacement, mixed BC) equals solve_elastic member
   by member, CG iteration counts included; mixed-BC lippmann_schwinger raises.
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import sys
sys.path.insert(0, "src")

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fftjax.generation.rve import make_random_composite_rve
from fftjax.materialmodels.elastic import LinearElasticIsotropic, TransverseIsotropic
from fftjax.problems.elastic import solve_elastic, solve_elastic_batch
from fftjax.problems.utils.loadcases import free_surface_control
from fftjax.solvers.batch import batch_layout, run_batched


@pytest.mark.parametrize("batch, cap, expected", [
    (5, 8, (5, 1)), (5, 4, (3, 2)), (6, 4, (3, 2)), (7, 4, (4, 2)), (5, 1, (1, 5)),
])
def test_batch_layout(batch, cap, expected):
    if jax.local_device_count() < cap:
        pytest.skip(f"needs {cap} local devices")
    assert batch_layout(batch, cap) == expected


@pytest.mark.parametrize("n_devices", [1, 3])
def test_run_batched_matches_loop(n_devices):
    if jax.local_device_count() < n_devices:
        pytest.skip(f"needs {n_devices} local devices")
    x = jnp.arange(5 * 4, dtype=float).reshape(5, 4)
    y = jnp.arange(5, dtype=float)
    w = jnp.array([1.0, -2.0, 3.0, 0.5])

    def fn(xi, yi, w):
        return {"dot": xi @ w + yi, "scaled": xi * yi}

    out = run_batched(fn, (x, y), (w,), n_devices=n_devices)
    for k in range(5):
        ref = fn(x[k], y[k], w)
        np.testing.assert_allclose(out["dot"][k], ref["dot"])
        np.testing.assert_allclose(out["scaled"][k], ref["scaled"])
    assert out["scaled"].shape == (5, 4)


MATERIALS = [LinearElasticIsotropic(E=3.76e3, nu=0.39),
             TransverseIsotropic(E_L=234e3, E_T=15e3, G_LT=15e3, nu_LT=0.2, G_TT=7e3)]


@pytest.fixture(scope="module")
def rves():
    cells = [make_random_composite_rve(phi=0.5, r_fiber=0.0035, dx=0.001, size_in_r=10,
                                       nz=2, K=15, seed=seed) for seed in range(3)]
    phases = [jnp.asarray(c[0].reshape(-1)) for c in cells]
    return phases, cells[-1][1], cells[-1][2]


def test_solve_elastic_batch_matches_sequential(rves):
    phases, n, L = rves
    eps = jnp.zeros((3, 3)).at[1, 1].set(0.01)
    control = free_surface_control(1, 1)
    b = solve_elastic_batch(n, L, jnp.stack(phases), MATERIALS, eps, control=control,
                            toler_lin=1e-8, maxiter_lin=2000)
    assert b.sigma.shape == (3, 3, 3, np.prod(n))
    for k, p in enumerate(phases):
        r = solve_elastic(n, L, p, MATERIALS, eps, formulation="displacement", control=control,
                          toler_lin=1e-8, maxiter_lin=2000, n_devices=1)[0].solution
        np.testing.assert_allclose(b.sigma[k], r.sigma, rtol=0, atol=1e-10 * float(jnp.max(jnp.abs(r.sigma))))
        np.testing.assert_allclose(b.eps_bar[k], r.eps_bar, atol=1e-12)
        assert int(jnp.asarray(b.solution.status.iterations)[k]) == int(r.solution.status.iterations)
        assert bool(jnp.asarray(b.converged)[k])


def test_mixed_bc_lippmann_schwinger_refused(rves):
    phases, n, L = rves
    with pytest.raises(ValueError, match="cannot be batched"):
        solve_elastic_batch(n, L, jnp.stack(phases), MATERIALS, jnp.zeros((3, 3)).at[0, 0].set(0.01),
                            formulation="lippmann_schwinger", control=free_surface_control(0, 0))
