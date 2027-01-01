"""
Correctness check for the scalar FFT-CG solvers' automatic domain
decomposition (``solvers/elliptic/scalar.py``): ``solve_damage_helmholtz_cg``
with a scalar Gc and with a per-voxel Gc (needs a distributed
gradient/divergence, not just a Laplacian), and
``solve_scalar_transport`` (its own DC-bin macroscopic-gradient trick,
pure gradient-BC and mixed flux-BC), plus the transient transport step.
All run one body under ``solvers.slabs.run_on_slabs`` (shard_map); see
``test_problems_elastic_distributed.py`` for the vector (elasticity) solvers.

Same isolation caveat as the other ``dev_pmap`` tests: run standalone, not
inside the full ``pytest test/`` sweep. Fake device count via ``DEVICES``
(default 4):

    DEVICES=2 python -m pytest test/test_solvers_elliptic_scalar_distributed.py -v
    DEVICES=8 python -m pytest test/test_solvers_elliptic_scalar_distributed.py -v
"""

import os

N_DEVICES = int(os.environ.get("DEVICES", "4"))
os.environ.setdefault("XLA_FLAGS", f"--xla_force_host_platform_device_count={N_DEVICES}")

import sys

sys.path.insert(0, "src")

import numpy as np
import pytest

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)
import jax
import jax.numpy as jnp

from fftjax.materialmodels.assembly import assemble_K_field
from fftjax.materialmodels.thermal.isotropic import ThermalConductivityIsotropic
from fftjax.operators.green import build_freq_grid
from fftjax.solvers.elliptic.scalar import (
    solve_damage_helmholtz_cg, solve_scalar_transport,
)
from fftjax.solvers.parabolic.scalar import gradient_and_flux, solve_backward_euler_step

# N[0] and N[1] must both be divisible by N_DEVICES -- scale the grid with it.
N = (2 * N_DEVICES, 2 * N_DEVICES, 8)
if os.environ.get("GRID") == "2d":
    # GRID=2d: one voxel thick, where the halved y axis is padded for the exchange.
    N = (2 * N_DEVICES, 6 * N_DEVICES, 1)
L = (1.0, 1.0, 1.0)
NV = int(np.prod(N))


@pytest.fixture(autouse=True)
def _split_tiny_grid(monkeypatch):
    """Policy "all N devices": auto keeps this 512-voxel grid on one device
    (utils.devices.MIN_VOXELS_PER_DEVICE), so n_devices=None would compare 1 with 1."""
    monkeypatch.setattr("fftjax.utils.devices._decompose", N_DEVICES)


def _require_multi_device():
    if jax.local_device_count() < N_DEVICES:
        pytest.skip(
            f"need {N_DEVICES} local devices (got {jax.local_device_count()}) -- "
            "XLA_FLAGS device count must be set before the first `import jax` in "
            "this process; run this file on its own, not inside the full `pytest test/` sweep"
        )


def _compare(fn, *args, tol_1=1e-10, tol_n=1e-6, **kwargs):
    """Run fn at n_devices=1 (single-device oracle) and n_devices=None
    (auto-detected) -- both must agree, at tol_1 if this process actually
    has only 1 device (byte-identical fallback), at the looser tol_n once
    real cross-device pmap arithmetic is exercised."""
    out_1 = fn(*args, n_devices=1, **kwargs)
    out_n = fn(*args, n_devices=None, **kwargs)
    first = jax.tree_util.tree_leaves(out_n)[0]
    assert len(first.sharding.device_set) == N_DEVICES, "n_devices=None did not split"
    tol = tol_1 if jax.local_device_count() == 1 else tol_n
    for a, b in zip(jax.tree_util.tree_leaves(out_1), jax.tree_util.tree_leaves(out_n)):
        a, b = np.asarray(a), np.asarray(b)
        if np.issubdtype(a.dtype, np.integer):
            # Iteration counts: the stop test sits at round-off, so the count may move by a few.
            assert np.all(np.abs(b - a) <= 3), (a, b)
        else:
            np.testing.assert_allclose(b, a, atol=tol, rtol=tol)
    return out_n


def test_helmholtz_homogeneous_distributed_matches_single_device():
    _require_multi_device()
    xi_flat = build_freq_grid(N, L)
    rng = np.random.default_rng(0)
    H_field = jnp.asarray(np.abs(rng.standard_normal(NV)))
    d_prev = jnp.zeros(NV)

    d, converged = _compare(
        solve_damage_helmholtz_cg, H_field, xi_flat, N, 1.0, 1.0e-3, d_prev,
        toler_lin=1e-10, maxiter_lin=500,
    )
    assert bool(converged.converged)


def test_helmholtz_heterogeneous_distributed_matches_single_device():
    """Exercises the distributed gradient/divergence path (div(Gc(x) grad d)),
    not just the homogeneous Laplacian trick."""
    _require_multi_device()
    xi_flat = build_freq_grid(N, L)
    rng = np.random.default_rng(1)
    H_field = jnp.asarray(np.abs(rng.standard_normal(NV)))
    Gc = jnp.asarray(1.0e-3 * (1.0 + 0.5 * rng.integers(0, 2, size=NV)))
    d_prev = jnp.zeros(NV)

    d, converged = _compare(
        solve_damage_helmholtz_cg, H_field, xi_flat, N, 1.0, Gc, d_prev,
        toler_lin=1e-10, maxiter_lin=500,
    )
    assert bool(converged.converged)


@pytest.mark.parametrize("het", [False, True])
def test_helmholtz_separate_floor_and_viscous_reference_distributed(het):
    """d_floor and x0 apart from d_prev (the staggered loop's viscous
    reference is the increment's damage, its floor the previous sweep's) must
    reach the sharded solve too -- and must change the answer, so the
    comparison is not between two solves that both ignored them."""
    _require_multi_device()
    xi_flat = build_freq_grid(N, L)
    rng = np.random.default_rng(4)
    H_field = jnp.asarray(np.abs(rng.standard_normal(NV)))
    d_n = jnp.asarray(0.1 * rng.random(NV))                   # viscous reference
    d_floor = jnp.asarray(np.clip(np.asarray(d_n) + 0.5 * rng.random(NV), 0, 1))
    Gc = (jnp.asarray(1.0e-3 * (1.0 + 0.5 * rng.integers(0, 2, size=NV)))
          if het else 1.0e-3)
    solver = solve_damage_helmholtz_cg
    kw = dict(toler_lin=1e-10, maxiter_lin=500, eta=0.5, dt=0.1)

    d, converged = _compare(solver, H_field, xi_flat, N, 1.0, Gc, d_n,
                            d_floor=d_floor, x0=d_floor, **kw)
    assert bool(converged.converged)
    assert bool(jnp.all(d >= d_floor))
    d_default, _ = solver(H_field, xi_flat, N, 1.0, Gc, d_n, n_devices=None, **kw)
    assert float(jnp.max(jnp.abs(d - d_default))) > 1e-3


def test_thermal_conduction_pure_gradient_bc_distributed_matches_single_device():
    _require_multi_device()
    xi_flat = build_freq_grid(N, L)
    rng = np.random.default_rng(2)
    phase = jnp.asarray(rng.integers(0, 2, size=NV))
    matrix = ThermalConductivityIsotropic(k=1.0, name="matrix")
    fiber = ThermalConductivityIsotropic(k=20.0, name="fiber")
    K_field = assemble_K_field([matrix, fiber], phase)
    grad_T_bar = jnp.array([1.0e-2, 0.0, 0.0])

    out = _compare(
        solve_scalar_transport, N, K_field, xi_flat, grad_T_bar,
        toler_lin=1e-10, maxiter_lin=500,
    )
    converged = out[-1]
    assert bool(converged.converged)


def test_thermal_conduction_mixed_flux_bc_distributed_matches_single_device():
    """Nonzero control -- exercises the DC-bin macroscopic-gradient
    injection with a genuinely nonzero, solved-for value, not the
    degenerate all-zero case the pure-gradient-BC test above takes."""
    _require_multi_device()
    xi_flat = build_freq_grid(N, L)
    rng = np.random.default_rng(3)
    phase = jnp.asarray(rng.integers(0, 2, size=NV))
    matrix = ThermalConductivityIsotropic(k=1.0, name="matrix")
    fiber = ThermalConductivityIsotropic(k=20.0, name="fiber")
    K_field = assemble_K_field([matrix, fiber], phase)
    grad_T_bar = jnp.array([1.0e-2, 0.0, 0.0])
    control = (0, 1, 0)  # flux-controlled in y

    out = _compare(
        solve_scalar_transport, N, K_field, xi_flat, grad_T_bar, control,
        toler_lin=1e-10, maxiter_lin=500,
    )
    converged = out[-1]
    assert bool(converged.converged)


@pytest.mark.parametrize("fn", ["step", "gradient_and_flux"])
def test_transient_transport_distributed_matches_single_device(fn):
    """Backward-Euler step (CG, Nyquist-projected RHS, source) and the no-solve gradient/flux."""
    _require_multi_device()
    xi_flat = build_freq_grid(N, L)
    rng = np.random.default_rng(5)
    phase = jnp.asarray(rng.integers(0, 2, size=NV))
    K_field = assemble_K_field([ThermalConductivityIsotropic(k=1.0, name="matrix"),
                                ThermalConductivityIsotropic(k=20.0, name="fiber")], phase)
    capacity = jnp.where(phase == 1, 2.0, 1.0)
    grad_bar = jnp.array([1.0e-2, 0.0, 5.0e-3])
    u_prev = jnp.asarray(rng.standard_normal(NV))
    if fn == "step":
        source = jnp.asarray(rng.random(NV))
        out = _compare(solve_backward_euler_step, N, K_field, capacity, xi_flat, grad_bar, u_prev,
                       0.1, source, toler_lin=1e-10, maxiter_lin=500)
        assert bool(out[-1].converged)
    else:
        _compare(gradient_and_flux, N, K_field, xi_flat, grad_bar, u_prev)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
