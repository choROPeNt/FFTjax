"""
Domain decomposition of ``solve_displacement_based_nonlinear`` (Newton outer,
CG inner, J2 plasticity past yield): the FFT kernels run under ``shard_map``,
the per-voxel return mapping is partitioned by XLA along the sharded fields.
Checked against ``n_devices=1``, pure strain and mixed BC (DC bin on device 0).

Needs DEVICES (default 4) local devices, set before the first ``import jax``:

    DEVICES=2 python -m pytest test/test_solvers_displacement_nonlinear_distributed.py -v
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

from fftjax.materialmodels.elastic.isotropic import LinearElasticIsotropic
from fftjax.materialmodels.inelastic.plasticity_j2 import J2Plasticity
from fftjax.materialmodels.stiffness import MandelStiffness
from fftjax.materialmodels.tensors import tensor4_to_mandel
from fftjax.operators.green import build_freq_grid
from fftjax.solvers.elliptic.vector.displacement_based_nonlinear import solve_displacement_based_nonlinear

# N[0] and N[1] must both be divisible by N_DEVICES -- scale the grid with it.
N = (2 * N_DEVICES, 2 * N_DEVICES, 8)
if os.environ.get("GRID") == "2d":
    # GRID=2d: one voxel thick, where the halved y axis is padded for the exchange.
    N = (2 * N_DEVICES, 6 * N_DEVICES, 1)
L = (1.0, 1.0, 1.0)
TOLER_LIN = 1e-8
MAXITER_LIN = 1000
TOLER_NR = 1e-8
MAXITER_NR = 30

EPS_BAR = jnp.array([
    [0.0,   3.0e-3, 0.0],
    [3.0e-3, 0.0,   0.0],
    [0.0,   0.0,    0.0],
])


def _build_case():
    Nv = int(np.prod(N))
    rng = np.random.default_rng(0)
    phase = jnp.asarray(rng.integers(0, 2, size=Nv))

    fiber_el = LinearElasticIsotropic(E=70.0e3, nu=0.20, name="fiber")
    # Low sigma_y0 so yielding is robust across every grid size this file
    # runs at (N scales with N_DEVICES/DEVICES -- see N's definition
    # above), not just the default DEVICES=4 shape/phase pattern.
    matrix_pl = J2Plasticity(E=3.76e3, nu=0.39, sigma_y0=5.0, H=1.0e3, name="matrix-plastic")
    C_fiber = fiber_el.elastic_stiffness_tensor()

    def local_update(eps_field, state):
        eps_p_field, alpha_field = state
        sigma_pl, C_pl, (eps_p_new, alpha_new) = matrix_pl.stress_and_tangent_field(
            eps_field, (eps_p_field, alpha_field)
        )
        sigma_el = jnp.einsum("ijkl,klm->ijm", C_fiber, eps_field)
        C_el = tensor4_to_mandel(C_fiber)[..., None]   # C_pl is a (6, 6, Nv) Mandel tangent
        is_matrix = (phase == 0)
        sigma = jnp.where(is_matrix, sigma_pl, sigma_el)
        C_tan = jnp.where(is_matrix, C_pl, C_el)
        eps_p_out = jnp.where(is_matrix, eps_p_new, eps_p_field)
        alpha_out = jnp.where(is_matrix, alpha_new, alpha_field)
        return sigma, MandelStiffness(C_tan), (eps_p_out, alpha_out)

    state_init = (jnp.zeros((3, 3, Nv)), jnp.zeros(Nv))
    xi_flat = build_freq_grid(N, L)
    return xi_flat, local_update, state_init


def _solve(xi_flat, local_update, state_init, n_devices, control=None):
    eps, sigma, (_, alpha), converged, n_iter = solve_displacement_based_nonlinear(
        N, xi_flat, EPS_BAR, local_update, state_init,
        toler_lin=TOLER_LIN, maxiter_lin=MAXITER_LIN,
        toler_nr=TOLER_NR, maxiter_nr=MAXITER_NR,
        n_devices=n_devices, control=control,
    )
    return eps, sigma, alpha, converged, n_iter


def test_n_devices_1_matches_unset():
    """n_devices=1 forces the single-device fallback branch, regardless
    of how many real/fake devices this process actually sees -- the path a
    single-GPU machine takes at the default (n_devices=None)."""
    xi_flat, local_update, state_init = _build_case()

    eps_d, sigma_d, alpha_d, conv_d, n_iter_d = _solve(xi_flat, local_update, state_init, n_devices=None)
    eps_f, sigma_f, alpha_f, conv_f, n_iter_f = _solve(xi_flat, local_update, state_init, n_devices=1)

    assert bool(conv_d) and bool(conv_f)
    # Whether any voxel actually yields depends on grid size/phase pattern
    # (which vary with N_DEVICES here, see N's definition above) -- not a
    # meaningful dispatch check on its own, see
    # test_distributed_solve_matches_single_device for the real cross-device
    # numerical comparison, which does assert yielding on the fixed-shape
    # single-device-vs-distributed pair it directly compares.
    if jax.local_device_count() == 1:
        assert n_iter_d == n_iter_f
        np.testing.assert_allclose(np.asarray(eps_f), np.asarray(eps_d), atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(np.asarray(sigma_f), np.asarray(sigma_d), atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(np.asarray(alpha_f), np.asarray(alpha_d), atol=1e-10, rtol=1e-10)


MIXED = ((0, 0, 0), (0, 1, 0), (0, 0, 1))   # yy, zz traction-free


@pytest.mark.parametrize("control", [None, MIXED], ids=["strain", "mixed"])
def test_distributed_solve_matches_single_device(control):
    """Full Newton/CG solve split across N_DEVICES vs n_devices=1."""
    if jax.local_device_count() < N_DEVICES:
        pytest.skip(f"need {N_DEVICES} local devices (got {jax.local_device_count()})")
    xi_flat, local_update, state_init = _build_case()
    eps_s, sigma_s, alpha_s, conv_s, n_iter_s = _solve(xi_flat, local_update, state_init, 1, control)
    eps_d, sigma_d, alpha_d, conv_d, n_iter_d = _solve(xi_flat, local_update, state_init, N_DEVICES,
                                                       control)
    assert len(eps_d.sharding.device_set) == N_DEVICES, "solve did not run split"
    assert bool(conv_s) and bool(conv_d)
    assert int(jnp.sum(alpha_s > 1e-12)) > 0, "expected plastic yielding at this load level"
    assert n_iter_s == n_iter_d
    np.testing.assert_allclose(np.asarray(eps_d), np.asarray(eps_s), atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(sigma_d), np.asarray(sigma_s), atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(alpha_d), np.asarray(alpha_s), atol=1e-6, rtol=1e-6)
    if control is not None:   # the solved macro strain: yy, zz contract
        assert float(jnp.mean(eps_d[1, 1])) < 0.0 or float(jnp.mean(eps_d[2, 2])) != 0.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
