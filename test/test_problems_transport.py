"""
Standalone test for the scalar transport problem (problems/transport.py):
heat conduction and diffusion, picked by the material type.

Checks
------
1. Laminate effective diffusivity and conductivity: harmonic mean normal to
   the layers, arithmetic mean in-plane, zero off-diagonal; both physics
   give the same tensor for the same coefficients.
2. Transient diffusion without source conserves mass (mean c) and relaxes
   to the uniform mean; IncrementResult.t is the time, step 0 the initial
   state (no solve).
3. Transient heat with a source in one phase: int rho_cp T' grows by
   int s * t exactly; T_mean/T_max reach macroscopic() (and the monitor).
4. fields(): the absolute field is grad_bar . x + u' at voxel centers.
5. The material type picks the quantity (field and macroscopic names); mixed
   families are rejected; the increment is a pytree with static names.
6. The factory builds the thermal and diffusion models from config and
   requires fiber_dir for the transversely isotropic ones.

Usage
-----
    python -m pytest test/test_problems_transport.py
"""

import sys
sys.path.insert(0, "src")

import utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)
import jax.numpy as jnp
import numpy as np
import pytest

from materialmodels.diffusion.fickian import DiffusivityIsotropic, DiffusivityTransverseIsotropic
from materialmodels.factory import build_material
from materialmodels.thermal.isotropic import ThermalConductivityIsotropic
from problems.transport import (
    TransportIncrement, effective_transport_tensor, solve_transport, solve_transport_transient,
)

n, L = (32, 8, 4), (1.0, 0.25, 0.125)
Nv = int(np.prod(n))
layer = np.indices(n).reshape(3, -1)[0] >= n[0] // 2
phase = jnp.asarray(layer.astype(int))
d1, d2 = 0.2, 5.0

# ── [1] laminate bounds ─────────────────────────────────────────────────────
D_eff = effective_transport_tensor(n, L, phase, [DiffusivityIsotropic(d1), DiffusivityIsotropic(d2)])
harmonic, arithmetic = 1.0 / (0.5 / d1 + 0.5 / d2), 0.5 * (d1 + d2)
np.testing.assert_allclose(np.diag(D_eff), [harmonic, arithmetic, arithmetic], rtol=1e-6)
np.testing.assert_allclose(D_eff - np.diag(np.diag(D_eff)), 0.0, atol=1e-10)
K_eff = effective_transport_tensor(n, L, phase, [ThermalConductivityIsotropic(d1), ThermalConductivityIsotropic(d2)])
np.testing.assert_allclose(K_eff, D_eff, rtol=1e-12, atol=1e-14)
print(f"[1] laminate D_eff diag = {np.round(np.diag(D_eff), 6)} (harmonic {harmonic:.6f}, "
      f"arithmetic {arithmetic:.6f}) -- PASSED")

# ── [2] transient diffusion conserves mass, relaxes to the mean ─────────────
c0 = jnp.asarray(np.where(layer, 1.0, 0.0))
times = np.linspace(0.02, 2.0, 25)
res = solve_transport_transient(n, L, phase, [DiffusivityIsotropic(d1), DiffusivityIsotropic(d2)],
                                times, u_init=c0)
assert [r.t for r in res] == [0.0, *map(float, times)] and [r.step for r in res] == list(range(len(times) + 1))
assert int(res[0].solution.statuses()["cg"].iterations) == 0, "step 0 is the initial state, no solve"
np.testing.assert_allclose(np.asarray(res[0].solution.u_prime), np.asarray(c0))
for r in res:
    assert bool(r.solution.converged)
    assert abs(float(jnp.mean(r.solution.u_prime)) - 0.5) < 1e-10, "mass must be conserved"
spread = [float(jnp.max(r.solution.u_prime) - jnp.min(r.solution.u_prime)) for r in res]
assert spread[-1] < 0.05 * spread[0] and all(b <= a + 1e-12 for a, b in zip(spread, spread[1:]))
print(f"[2] diffusion: mass conserved, spread {spread[0]:.3f} -> {spread[-1]:.2e} -- PASSED")

# ── [3] transient heat with a source in one phase ───────────────────────────
mats = [ThermalConductivityIsotropic(0.2, rho_cp=1.5), ThermalConductivityIsotropic(1.0, rho_cp=3.0)]
cap = np.where(layer, 3.0, 1.5)
s = jnp.asarray(np.where(layer, 2.0, 0.0))
res = solve_transport_transient(n, L, phase, mats, [0.1, 0.3, 0.6], source=s)
for r in res:
    stored = float(jnp.sum(cap * r.solution.u_prime))
    assert abs(stored - float(jnp.sum(s)) * r.t) < 1e-8 * float(jnp.sum(s)), (r.t, stored)
macro = res[-1].solution.macroscopic()
assert {"grad_T_bar", "flux_bar", "T_mean", "T_max"} <= set(macro)
print("[3] heat source: int rho_cp T' = int s t -- PASSED")

# ── [4] absolute field in fields() ──────────────────────────────────────────
inc = solve_transport(n, L, phase, [DiffusivityIsotropic(d1), DiffusivityIsotropic(d2)],
                      jnp.array([1.0, 0.0, 0.0]), toler_lin=1e-10)[0].solution
f = inc.fields(n, L)
x = (np.arange(n[0]) + 0.5) * L[0] / n[0]
np.testing.assert_allclose(f["concentration"] - f["concentration_fluctuation"],
                           np.broadcast_to(x[:, None, None], n), atol=1e-12)
assert f["gradient"].shape == (*n, 3) and f["flux"].shape == (*n, 3)
print("[4] fields(): concentration = grad_c_bar . x + c' -- PASSED")

# ── [5] quantity from the material type ─────────────────────────────────────
assert (inc.quantity, inc.symbol) == ("concentration", "c")
assert {"grad_c_bar", "c_mean"} <= set(inc.macroscopic())
assert res[-1].solution.quantity == "temperature"
with pytest.raises(TypeError):
    effective_transport_tensor(n, L, phase, [DiffusivityIsotropic(d1), ThermalConductivityIsotropic(d2)])
import jax  # noqa: E402
assert all(not isinstance(x, str) for x in jax.tree_util.tree_leaves(inc))
assert jax.tree_util.tree_map(lambda x: x, inc).quantity == "concentration"
assert isinstance(inc, TransportIncrement)
print("[5] quantity from the material type, static pytree names -- PASSED")

# ── [6] factory ─────────────────────────────────────────────────────────────
m = build_material({"model": "diffusion_isotropic", "D": "2.5e-3", "name": "epoxy"})
assert isinstance(m, DiffusivityIsotropic) and m.D == 2.5e-3 and m.capacity == 1.0
m = build_material({"model": "thermal_isotropic", "k": 0.2, "rho_cp": 1.7e6})
assert m.capacity == 1.7e6
m = build_material({"model": "diffusion_transverse_isotropic", "D_L": 1.0, "D_T": 0.1, "fiber_dir": [1, 0, 0]})
assert isinstance(m, DiffusivityTransverseIsotropic)
np.testing.assert_allclose(np.asarray(m.transport_tensor()), np.diag([1.0, 0.1, 0.1]))
with pytest.raises(ValueError):
    build_material({"model": "thermal_transverse_isotropic", "k_L": 1.0, "k_T": 0.1})
print("[6] factory -- PASSED")

print("\ntest_problems_transport: all checks passed")
