"""
learning.extractors.effective_modulus: free-lateral-surface (mixed-BC)
modulus and Poisson's ratios.

1. Homogeneous material, loaded along x and along y: exactly its own E and nu.
2. An off-diagonal component raises ValueError.
3. Two-phase composite: identical to the hand-written mixed-BC solve of
   notebooks/mechanics/lin-elastic_mixed-BC.ipynb it was factored out of.
"""

import sys
sys.path.insert(0, "src")

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)
import jax.numpy as jnp
import numpy as np
import pytest

from fftjax.generation.rve import make_square_composite_rve
from fftjax.materialmodels.elastic.isotropic import LinearElasticIsotropic
from fftjax.problems.elastic import solve_elastic
from fftjax.learning.extractors import effective_modulus

n_homog = (8, 8, 8)
L_homog = (1.0, 1.0, 1.0)
phase_homog = jnp.zeros(int(np.prod(n_homog)), dtype=int)
mat = LinearElasticIsotropic(E=7000.0, nu=0.3, name="homogeneous")


@pytest.mark.parametrize("axis", [0, 1])
def test_homogeneous_is_exact(axis):
    E, nu, converged = effective_modulus(phase_homog, [mat], n_homog, L_homog, component=(axis, axis))
    assert converged
    assert abs(E - mat.E) / mat.E < 1e-6
    for k in range(3):
        if k != axis:
            assert abs(nu[k] - mat.nu) < 1e-6


def test_off_diagonal_component_raises():
    with pytest.raises(ValueError):
        effective_modulus(phase_homog, [mat], n_homog, L_homog, component=(0, 1))


def test_composite_matches_hand_written_solve():
    phase_np, n, L, _ = make_square_composite_rve(phi=0.35, r_fiber=0.1, dx=0.02, N_min=20)
    phase = jnp.array(phase_np.reshape(-1))
    materials = [
        LinearElasticIsotropic(E=3500.0, nu=0.35, name="epoxy matrix"),
        LinearElasticIsotropic(E=70000.0, nu=0.20, name="glass fiber"),
    ]
    E_new, nu_new, converged = effective_modulus(phase, materials, n, L, component=(0, 0), eps0=1.0e-3)
    assert converged

    sol = solve_elastic(
        n, L, phase, materials, jnp.array([[1.0e-3, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        formulation="displacement", control=((0, 0, 0), (0, 1, 0), (0, 0, 1)), stress_goal=jnp.zeros((3, 3)),
        toler_lin=1e-6, maxiter_lin=200,
    )[0].solution
    E_ref = float(jnp.mean(sol.sigma[0, 0])) / float(sol.eps_bar[0, 0])
    assert abs(E_new - E_ref) < 1e-9
    assert abs(nu_new[1] - float(-sol.eps_bar[1, 1] / sol.eps_bar[0, 0])) < 1e-9
    assert abs(nu_new[2] - float(-sol.eps_bar[2, 2] / sol.eps_bar[0, 0])) < 1e-9


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
