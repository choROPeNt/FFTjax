"""
solvers/elliptic/scalar.py's solve_scalar_transport (heat conduction) against
closed-form cases.

1. Homogeneous medium: T' = 0 and flux_bar = -k grad_T_bar.
2. Two-phase laminate normal to x: harmonic mean across the layers,
   arithmetic mean along them.
3. Mixed gradient/flux BC: flux-controlled entries hit their targets, the
   gradient-controlled one stays as prescribed.
"""

import sys
sys.path.insert(0, "src")

import utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)
import jax.numpy as jnp
import numpy as np
import pytest

from operators.green import build_freq_grid
from materialmodels.assembly import assemble_K_field
from materialmodels.thermal.isotropic import ThermalConductivityIsotropic
from solvers.elliptic.scalar import solve_scalar_transport

L = (1.0, 1.0, 1.0)
k1, k2 = 2.0, 8.0
materials = [ThermalConductivityIsotropic(k1, "phase0"), ThermalConductivityIsotropic(k2, "phase1")]


def _laminate(n):
    """Layers normal to x, equal volume fraction."""
    phase = np.zeros(n, dtype=int)
    phase[n[0] // 2:, :, :] = 1
    return assemble_K_field(materials, jnp.array(phase.ravel()))


def test_homogeneous():
    n = (16, 4, 4)
    K = assemble_K_field([ThermalConductivityIsotropic(k1)], jnp.zeros(int(np.prod(n)), dtype=int))
    grad_bar = jnp.array([1.0, 0.5, -0.3])
    _, flux, T_prime, _, _, status = solve_scalar_transport(
        n, K, build_freq_grid(n, L), grad_bar, toler_lin=1e-10, maxiter=2000)
    assert bool(status.converged)
    assert float(jnp.max(jnp.abs(T_prime))) < 1e-8
    assert jnp.allclose(jnp.mean(flux, axis=-1), -k1 * grad_bar, atol=1e-8)


@pytest.mark.parametrize("direction, k_expected", [
    (0, 1.0 / (0.5 / k1 + 0.5 / k2)),        # across the layers: series
    (1, 0.5 * k1 + 0.5 * k2),                # along the layers: parallel
])
def test_laminate_bounds(direction, k_expected):
    n = (32, 4, 4)
    grad_bar = jnp.zeros(3).at[direction].set(1.0)
    _, flux, _, _, _, status = solve_scalar_transport(
        n, _laminate(n), build_freq_grid(n, L), grad_bar, toler_lin=1e-10, maxiter=2000)
    assert bool(status.converged)
    flux_bar = jnp.mean(flux, axis=-1)
    assert abs(-float(flux_bar[direction]) - k_expected) < 1e-4
    others = [i for i in range(3) if i != direction]
    assert float(jnp.max(jnp.abs(flux_bar[jnp.array(others)]))) < 1e-8


def test_mixed_gradient_flux_bc():
    n = (16, 16, 4)
    grad_bar = jnp.array([1.0, 0.0, 0.0])
    flux_goal = jnp.array([0.0, -0.7, 0.3])
    _, flux, _, _, grad_bar_out, status = solve_scalar_transport(
        n, _laminate(n), build_freq_grid(n, L), grad_bar, control=(0, 1, 1), flux_goal=flux_goal,
        toler_lin=1e-10, maxiter=3000)
    assert bool(status.converged)
    flux_bar = jnp.mean(flux, axis=-1)
    assert abs(float(flux_bar[1]) - float(flux_goal[1])) < 1e-4
    assert abs(float(flux_bar[2]) - float(flux_goal[2])) < 1e-4
    assert abs(float(grad_bar_out[0]) - float(grad_bar[0])) < 1e-10


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
