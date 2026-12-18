"""
problems/transport.py: heat conduction and diffusion, picked by the material type.

1. Laminate: harmonic mean across the layers, arithmetic along them, zero
   off-diagonal; both physics give the same tensor.
2. Transient diffusion without source conserves mass and relaxes to the mean;
   step 0 is the initial state (no solve).
3. Transient heat with a source: int rho_cp T' = int s t exactly.
4. fields(): the absolute field is grad_bar . x + u' at voxel centers.
5. The material type picks the quantity; mixed families are rejected; the
   increment is a pytree with static names.
6. The factory builds both families and requires fiber_dir for the TI ones.
"""

import sys
sys.path.insert(0, "src")

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fftjax.materialmodels.diffusion.fickian import DiffusivityIsotropic, DiffusivityTransverseIsotropic
from fftjax.materialmodels.base import TransportModel
from fftjax.materialmodels.factory import build_material
from fftjax.materialmodels.thermal.isotropic import ThermalConductivityIsotropic
from fftjax.problems.transport import (
    TransportIncrement, effective_transport_tensor, solve_transport, solve_transport_transient,
)

n, L = (32, 8, 4), (1.0, 0.25, 0.125)
Nv = int(np.prod(n))
layer = np.indices(n).reshape(3, -1)[0] >= n[0] // 2
phase = jnp.asarray(layer.astype(int))
d1, d2 = 0.2, 5.0
diffusion = [DiffusivityIsotropic(d1), DiffusivityIsotropic(d2)]


@pytest.fixture(scope="module")
def heat_run():
    """Transient heat with a source in one phase."""
    mats = [ThermalConductivityIsotropic(0.2, rho_cp=1.5), ThermalConductivityIsotropic(1.0, rho_cp=3.0)]
    s = jnp.asarray(np.where(layer, 2.0, 0.0))
    return solve_transport_transient(n, L, phase, mats, [0.1, 0.3, 0.6], source=s), s


@pytest.fixture(scope="module")
def steady_diffusion():
    return solve_transport(n, L, phase, diffusion, jnp.array([1.0, 0.0, 0.0]), toler_lin=1e-10)[0].solution


def test_laminate_bounds():
    D_eff = effective_transport_tensor(n, L, phase, diffusion)
    harmonic, arithmetic = 1.0 / (0.5 / d1 + 0.5 / d2), 0.5 * (d1 + d2)
    np.testing.assert_allclose(np.diag(D_eff), [harmonic, arithmetic, arithmetic], rtol=1e-6)
    np.testing.assert_allclose(D_eff - np.diag(np.diag(D_eff)), 0.0, atol=1e-10)
    K_eff = effective_transport_tensor(n, L, phase, [ThermalConductivityIsotropic(d1), ThermalConductivityIsotropic(d2)])
    np.testing.assert_allclose(K_eff, D_eff, rtol=1e-12, atol=1e-14)


def test_transient_diffusion_conserves_mass():
    c0 = jnp.asarray(np.where(layer, 1.0, 0.0))
    times = np.linspace(0.02, 2.0, 25)
    res = solve_transport_transient(n, L, phase, diffusion, times, u_init=c0)
    assert [r.t for r in res] == [0.0, *map(float, times)]
    assert [r.step for r in res] == list(range(len(times) + 1))
    assert int(res[0].solution.statuses()["cg"].iterations) == 0, "step 0 is the initial state, no solve"
    np.testing.assert_allclose(np.asarray(res[0].solution.u_prime), np.asarray(c0))
    for r in res:
        assert bool(r.solution.converged)
        assert abs(float(jnp.mean(r.solution.u_prime)) - 0.5) < 1e-10, "mass must be conserved"
    spread = [float(jnp.max(r.solution.u_prime) - jnp.min(r.solution.u_prime)) for r in res]
    assert spread[-1] < 0.05 * spread[0] and all(b <= a + 1e-12 for a, b in zip(spread, spread[1:]))


def test_transient_heat_source(heat_run):
    res, s = heat_run
    cap = np.where(layer, 3.0, 1.5)
    for r in res:
        stored = float(jnp.sum(cap * r.solution.u_prime))
        assert abs(stored - float(jnp.sum(s)) * r.t) < 1e-8 * float(jnp.sum(s)), (r.t, stored)
    assert {"grad_T_bar", "flux_bar", "T_mean", "T_max"} <= set(res[-1].solution.macroscopic())


def test_absolute_field(steady_diffusion):
    f = steady_diffusion.fields(n, L)
    x = (np.arange(n[0]) + 0.5) * L[0] / n[0]
    np.testing.assert_allclose(f["concentration"] - f["concentration_fluctuation"],
                               np.broadcast_to(x[:, None, None], n), atol=1e-12)
    assert f["gradient"].shape == (*n, 3) and f["flux"].shape == (*n, 3)


def test_quantity_from_material_type(steady_diffusion, heat_run):
    inc = steady_diffusion
    assert (inc.quantity, inc.symbol) == ("concentration", "c")
    assert {"grad_c_bar", "c_mean"} <= set(inc.macroscopic())
    assert heat_run[0][-1].solution.quantity == "temperature"
    with pytest.raises(TypeError):
        effective_transport_tensor(n, L, phase, [DiffusivityIsotropic(d1), ThermalConductivityIsotropic(d2)])
    assert all(not isinstance(x, str) for x in jax.tree_util.tree_leaves(inc))
    assert jax.tree_util.tree_map(lambda x: x, inc).quantity == "concentration"
    assert isinstance(inc, TransportIncrement)


def test_factory():
    m = build_material({"model": "diffusion_isotropic", "D": "2.5e-3", "name": "epoxy"})
    assert isinstance(m, DiffusivityIsotropic) and m.D == 2.5e-3 and m.capacity == 1.0
    assert build_material({"model": "thermal_isotropic", "k": 0.2, "rho_cp": 1.7e6}, kind=TransportModel).capacity == 1.7e6
    m = build_material({"model": "diffusion_transverse_isotropic", "D_L": 1.0, "D_T": 0.1, "fiber_dir": [1, 0, 0]})
    assert isinstance(m, DiffusivityTransverseIsotropic)
    np.testing.assert_allclose(np.asarray(m.transport_tensor()), np.diag([1.0, 0.1, 0.1]))
    with pytest.raises(ValueError):
        build_material({"model": "thermal_transverse_isotropic", "k_L": 1.0, "k_T": 0.1})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
