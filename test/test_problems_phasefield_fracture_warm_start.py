"""
Tests for the warm-started mechanics of solve_phasefield_fracture_incremental.

1. displacement formulation, free surfaces, a seeded crack: warm_start gives the
   same response as the cold start within the solver tolerance, in fewer CG iterations.
2. the same for lippmann_schwinger (with the Anderson-accelerated outer loop).

Run with:  python -m pytest test/test_problems_phasefield_fracture_warm_start.py -v
"""

import sys
sys.path.insert(0, "src")

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

import jax.numpy as jnp
import numpy as np
import pytest

from fftjax.materialmodels.elastic.isotropic import LinearElasticIsotropic
from fftjax.problems.phasefield_fracture import solve_phasefield_fracture_incremental
from fftjax.problems.utils.loadcases import free_surface_control

n = (16, 16, 1)
h = 0.1
L = tuple(ni * h for ni in n)
Nv = int(np.prod(n))
l0 = 2.0 * h
mat = LinearElasticIsotropic(E=1400.0, nu=0.39, k_res=1e-4)
phase = jnp.zeros(Nv, dtype=int)
_idx = np.indices(n)
# An inclined pre-crack: couples the driven tension to the free shears.
_seed = (np.abs((_idx[0] - 8) - (_idx[1] - 8) // 2) <= 0) & (np.abs(_idx[1] - 8) <= 3)
d0 = jnp.asarray(_seed.reshape(-1) * 0.96)
H0 = jnp.asarray(_seed.reshape(-1) * 20.0)
eps_bar = jnp.zeros((3, 3)).at[0, 0].set(0.02)
KW = dict(stepping="fixed", dt_step=0.25, control=free_surface_control(0, 0),
          stress_goal=jnp.zeros((3, 3)), toler_lin=1e-7, maxiter_lin=2000, toler_helm=1e-7,
          maxiter_helm=500, toler_st_abs=1e-4, toler_st_rel=1e-5, maxiter_st=100)


@pytest.mark.parametrize("formulation, extra", [
    ("displacement", {}),
    ("lippmann_schwinger", {"toler_outer": 1e-6, "accel_outer": True}),
])
def test_warm_start_matches_cold(formulation, extra):
    def run(warm):
        res = solve_phasefield_fracture_incremental(
            n, L, phase, [mat], eps_bar, l0, 2.0 * l0, d_init=d0, H_init=H0,
            formulation=formulation, warm_start=warm, **KW, **extra)
        sol = res[-1].solution
        its = sum(int(r.solution.mechanics.status.iterations) for r in res)
        return sol, its, all(bool(r.solution.staggered.converged) for r in res)

    cold, it_cold, ok_cold = run(False)
    warm, it_warm, ok_warm = run(True)
    assert ok_cold and ok_warm
    assert it_warm < it_cold
    s_c, s_w = float(jnp.mean(cold.sigma[0, 0])), float(jnp.mean(warm.sigma[0, 0]))
    assert abs(s_w - s_c) / abs(s_c) < 1e-3
    assert float(jnp.max(jnp.abs(warm.d - cold.d))) < 5e-3
    print(f"{formulation}: mechanics CG {it_cold} -> {it_warm}, sigma_xx {s_c:.4f} / {s_w:.4f}")
