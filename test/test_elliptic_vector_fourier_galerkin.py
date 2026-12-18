"""
solvers/elliptic/vector/fourier_galerkin.py.

1. Random heterogeneous stiffness, pure strain BC: mean(eps) = eps_bar = eps_bar_out,
   and A(delta) = b (recomputed independently).
2. Glass/epoxy RVE: converges, tau_xy within 10% of solve_lippmann_schwinger.
3. Homogeneous, mixed BC (uniaxial stress): closed-form eps_bar exactly
   (zero fluctuation for a homogeneous body).
4. FourierGalerkinSolver reproduces solve_fourier_galerkin.
5. solve_lippmann_schwinger_dc (Kabel et al 2016: same DC-bin identity, Green's
   operator instead of the projector) reproduces the same closed form.
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import sys
sys.path.insert(0, "src")

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)
import jax.numpy as jnp
import numpy as np
import pytest

from fftjax.generation.rve import make_square_composite_rve
from fftjax.materialmodels.assembly import assemble_C_field
from fftjax.materialmodels.elastic.isotropic import LinearElasticIsotropic
from fftjax.operators.galerkin import build_galerkin_projector
from fftjax.operators.general_functions import ddot42
from fftjax.operators.green import GreenOperatorWillot
from fftjax.operators.projection import Gamma0Operator
from fftjax.solvers.elliptic.vector.fourier_galerkin import solve_fourier_galerkin, FourierGalerkinSolver
from fftjax.solvers.elliptic.vector.lippmann_schwinger import solve_lippmann_schwinger, solve_lippmann_schwinger_dc

eps_bar = jnp.array([[0.0, 1.0e-3, 0.0], [1.0e-3, 0.0, 0.0], [0.0, 0.0, 0.0]])

# homogeneous mixed-BC case (3-5)
n_h = (16, 16, 16)
L_h = (1.0, 1.0, 1.0)
mat_h = LinearElasticIsotropic(E=200e3, nu=0.3, name="steel")
C_h = assemble_C_field([mat_h], jnp.zeros(int(np.prod(n_h)), dtype=int))
galerkin_h = build_galerkin_projector(n_h, L_h, scheme='rotated')
control_u = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
sigma_11_goal = 100.0
stress_goal_u = jnp.zeros((3, 3)).at[0, 0].set(sigma_11_goal)
eps_11_exact = sigma_11_goal / mat_h.E
eps_22_exact = -mat_h.nu * sigma_11_goal / mat_h.E


@pytest.fixture(scope="module")
def mixed_bc_solve():
    return solve_fourier_galerkin(n_h, C_h, galerkin_h, jnp.zeros((3, 3)), control_u, stress_goal_u,
                                  toler_lin=1e-10, maxiter_lin=2000)


def test_pure_strain_invariants():
    rng = np.random.default_rng(2)
    n, L = (4, 4, 4), (1.0, 1.0, 1.0)
    Nv = int(np.prod(n))
    I2 = jnp.eye(3)
    I4s = 0.5 * (jnp.einsum('ik,jl->ijkl', I2, I2) + jnp.einsum('il,jk->ijkl', I2, I2))
    IxI = jnp.einsum('ij,kl->ijkl', I2, I2)
    lam = jnp.asarray(rng.uniform(20.0, 80.0, size=(Nv,)))
    mu = jnp.asarray(rng.uniform(10.0, 50.0, size=(Nv,)))
    C = lam * IxI[..., None] + 2.0 * mu * I4s[..., None]

    galerkin = build_galerkin_projector(n, L, scheme='rotated')
    eps, _, delta, eps_bar_out, status = solve_fourier_galerkin(n, C, galerkin, eps_bar, toler_lin=1e-8, maxiter_lin=1000)
    assert bool(status.converged)
    assert jnp.allclose(jnp.mean(eps, axis=-1), eps_bar, atol=1e-10)
    assert jnp.allclose(eps_bar_out, eps_bar, atol=1e-10)

    gamma0 = Gamma0Operator(n, galerkin)
    Adelta = gamma0(ddot42(C, delta)).reshape(-1)
    b = -gamma0(ddot42(C, jnp.broadcast_to(eps_bar[:, :, None], (3, 3, Nv)))).reshape(-1)
    assert float(jnp.linalg.norm(Adelta - b) / jnp.linalg.norm(b)) < 1e-7


def test_composite_agrees_with_lippmann_schwinger():
    phase_np, n, L, _ = make_square_composite_rve(phi=0.5, r_fiber=0.005, dx=0.0002, N_min=32, nz=10)
    dx = tuple(Li / ni for Li, ni in zip(L, n))
    matrix = LinearElasticIsotropic(E=3.0e3, nu=0.35, name="epoxy matrix")
    fiber = LinearElasticIsotropic(E=70.0e3, nu=0.20, name="glass fiber")
    C = assemble_C_field([matrix, fiber], jnp.array(phase_np.reshape(-1)))

    _, sigma_fg, _, _, status = solve_fourier_galerkin(
        n, C, build_galerkin_projector(n, L, scheme='rotated'), eps_bar, toler_lin=1e-6, maxiter_lin=1000)
    assert bool(status.converged)
    green = GreenOperatorWillot(n, L, 0.5 * (matrix.lam + fiber.lam), 0.5 * (matrix.mu + fiber.mu), dx)
    _, sigma_ls, _, _ = solve_lippmann_schwinger(n, C, green, eps_bar, None, toler_lin=1e-6, maxiter_lin=1000)
    tau_fg, tau_ls = float(jnp.mean(sigma_fg[1, 0])), float(jnp.mean(sigma_ls[1, 0]))
    assert abs(tau_fg - tau_ls) / abs(tau_ls) < 0.10


def test_mixed_bc_closed_form(mixed_bc_solve):
    _, sigma, _, eps_bar_out, status = mixed_bc_solve
    assert bool(status.converged)
    assert abs(float(eps_bar_out[0, 0]) - eps_11_exact) < 1e-8
    assert abs(float(eps_bar_out[1, 1]) - eps_22_exact) < 1e-8
    assert abs(float(eps_bar_out[2, 2]) - eps_22_exact) < 1e-8
    sigma_mean = jnp.mean(sigma, axis=-1)
    assert abs(float(sigma_mean[0, 0]) - sigma_11_goal) < 1e-6
    assert abs(float(sigma_mean[1, 1])) < 1e-6


def test_solver_class_matches_function(mixed_bc_solve):
    eps, _, _, eps_bar_out, status = mixed_bc_solve
    result = FourierGalerkinSolver(n_h, galerkin_h, control=control_u, toler_lin=1e-10, maxiter_lin=2000).solve(
        C_h, jnp.zeros((3, 3)), stress_goal_u)
    assert bool(result.converged) == bool(status.converged)
    assert jnp.allclose(result.grad, eps, atol=1e-10)
    assert jnp.allclose(result.grad_bar, eps_bar_out, atol=1e-10)


def test_lippmann_schwinger_dc_closed_form():
    green = GreenOperatorWillot(n_h, L_h, mat_h.lam, mat_h.mu, tuple(Li / ni for Li, ni in zip(L_h, n_h)))
    _, _, _, eps_bar_out, status = solve_lippmann_schwinger_dc(
        n_h, C_h, green, jnp.zeros((3, 3)), control_u, stress_goal_u, toler_lin=1e-10, maxiter_lin=2000)
    assert bool(status.converged)
    assert abs(float(eps_bar_out[0, 0]) - eps_11_exact) < 1e-8
    assert abs(float(eps_bar_out[1, 1]) - eps_22_exact) < 1e-8


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
