"""
Standalone test for problems.inelastic.solve_inelastic, the load path of a
stateful microstructure (the Newton solve itself is tested in
test_solvers_displacement_nonlinear.py).

1. Elastic phases only: every load point reproduces solve_elastic.
2. Plastic matrix, load / unload: step 0 is the virgin state (no solve), the
   plastic state is carried (alpha grows on loading, stays on a small unload), and
   back at zero macro strain the mean shear stress is reversed.
3. A preload (nonzero stress target) makes t = 0 a real solve.

Usage
-----
    python -m pytest test/test_problems_inelastic.py
"""

import sys
sys.path.insert(0, "src")

import utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)
import jax.numpy as jnp
import numpy as np

from generation.rve import make_square_composite_rve
from materialmodels.elastic.isotropic import LinearElasticIsotropic
from materialmodels.inelastic.plasticity_j2 import J2Plasticity
from problems.elastic import solve_elastic
from problems.inelastic import solve_inelastic

phase_np, n, L, _ = make_square_composite_rve(phi=0.5, r_fiber=0.005, dx=0.0004, N_min=12, nz=1)
phase = jnp.array(phase_np.reshape(-1))
fiber = LinearElasticIsotropic(E=70.0e3, nu=0.20, name="glass")
SHEAR = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
NEWTON = dict(toler_lin=1e-10, maxiter_lin=2000, toler_nr=1e-9, maxiter_nr=30)


def shear(t: float) -> jnp.ndarray:
    return jnp.asarray(0.5 * t * SHEAR)


def test_elastic_phases_reproduce_solve_elastic():
    mats = [LinearElasticIsotropic(E=3.76e3, nu=0.39), fiber]
    res = solve_inelastic(n, L, phase, mats, shear, [0.0, 2e-3, -1e-3], **NEWTON)
    assert [r.step for r in res] == [0, 1, 2] and res[0].solution.n_iter == 0
    for r in res[1:]:
        ref = solve_elastic(n, L, phase, mats, shear(r.t), formulation="displacement",
                            toler_lin=1e-10, maxiter=2000)[0].solution
        assert bool(r.solution.converged)
        np.testing.assert_allclose(np.asarray(r.solution.sigma), np.asarray(ref.sigma),
                                   atol=1e-6 * float(jnp.abs(ref.sigma).max()))


def test_plastic_state_is_carried_along_the_path():
    mats = [J2Plasticity(E=3.76e3, nu=0.39, sigma_y0=50.0, H=1.0e3), fiber]
    res = solve_inelastic(n, L, phase, mats, shear, [0.0, 0.02, 0.04, 0.039, 0.0], **NEWTON)
    assert all(bool(r.solution.converged) for r in res)
    alpha = [float(jnp.max(r.solution.state[1])) for r in res]
    assert alpha[0] == 0.0 and alpha[1] > 0.0 and alpha[2] > alpha[1]
    assert np.isclose(alpha[3], alpha[2], rtol=1e-9)            # a small unload is elastic
    assert alpha[4] >= alpha[3]                                 # reverse yielding may follow
    # back at zero macro strain the plastic strain leaves a reversed mean shear stress
    tau = [float(jnp.mean(r.solution.sigma[0, 1])) for r in res]
    assert tau[2] > 0.0 and tau[4] < 0.0


def test_preload_solves_the_first_point():
    mats = [LinearElasticIsotropic(E=3.76e3, nu=0.39), fiber]
    control = ((1, 0, 0), (0, 0, 0), (0, 0, 0))
    goal = jnp.zeros((3, 3)).at[0, 0].set(10.0)
    res = solve_inelastic(n, L, phase, mats, shear, [0.0], control=control, stress_goal=goal, **NEWTON)
    sol = res[0].solution
    assert bool(sol.converged) and sol.n_iter > 0
    assert abs(float(jnp.mean(sol.sigma[0, 0])) - 10.0) < 1e-6
