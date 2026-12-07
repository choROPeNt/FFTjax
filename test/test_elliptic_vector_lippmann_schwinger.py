"""
solvers/elliptic/vector/lippmann_schwinger.py.

1. Random heterogeneous stiffness, both Green's-operator schemes:
   mean(eps) = eps_bar exactly (Gamma0 is zero at DC, so CG never moves the
   mean), and the returned delta solves A(delta) = b (recomputed independently).
2. Glass/epoxy RVE (notebooks/mechanics/lin-elastic_strain.ipynb): tau_xy = 7.625369 MPa.
3. LippmannSchwingerSolver reproduces solve_lippmann_schwinger.
4. solve_lippmann_schwinger_mixed_bc (Michel et al 1999 outer loop):
   (a) homogeneous uniaxial stress: closed-form eps_bar;
   (b) composite RVE: within 10% of the displacement formulation;
   (c) zero stress target (free surface) still converges: the outer tolerance
       once scaled by |macro_stress_goal|, which collapsed to its 1e-30 floor.
5. Transversely isotropic phase under mixed BC: the outer loop's default
   reference stiffness is the voxel-mean C, not the isotropized green_op
   medium (which made the undamped correction diverge to ~1e21).
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import sys
sys.path.insert(0, "src")

import utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)
import jax.numpy as jnp
import numpy as np
import pytest

from generation.rve import make_square_composite_rve
from materialmodels.assembly import assemble_C_field
from materialmodels.elastic import TransverseIsotropic
from materialmodels.elastic.isotropic import LinearElasticIsotropic
from operators.general_functions import ddot42
from operators.green import GreenOperatorBasic, GreenOperatorWillot, build_freq_grid, build_reference_green_operator
from operators.projection import Gamma0Operator
from solvers.elliptic.vector.displacement_based import solve_displacement_based
from solvers.elliptic.vector.lippmann_schwinger import (
    solve_lippmann_schwinger, solve_lippmann_schwinger_mixed_bc, LippmannSchwingerSolver,
)

# synthetic random problem (1, 4c)
n = (4, 4, 4)
L = (1.0, 1.0, 1.0)
dx = tuple(Li / ni for Li, ni in zip(L, n))
lam0, mu0 = 60.0, 30.0
Nv = int(np.prod(n))
_rng = np.random.default_rng(2)
_I2 = jnp.eye(3)
_I4s = 0.5 * (jnp.einsum('ik,jl->ijkl', _I2, _I2) + jnp.einsum('il,jk->ijkl', _I2, _I2))
_IxI = jnp.einsum('ij,kl->ijkl', _I2, _I2)
C_field = (jnp.asarray(_rng.uniform(20.0, 80.0, size=(Nv,))) * _IxI[..., None]
           + 2.0 * jnp.asarray(_rng.uniform(10.0, 50.0, size=(Nv,))) * _I4s[..., None])

eps_bar = jnp.array([[0.0, 1.0e-3, 0.0], [1.0e-3, 0.0, 0.0], [0.0, 0.0, 0.0]])
control_u = ((1, 0, 0), (0, 1, 0), (0, 0, 1))      # normal components stress-controlled
sigma_11_goal = 100.0
stress_goal_u = jnp.zeros((3, 3)).at[0, 0].set(sigma_11_goal)

SCHEMES = {
    "basic": GreenOperatorBasic(n, L, lam0, mu0),
    "willot": GreenOperatorWillot(n, L, lam0, mu0, dx),
}


@pytest.fixture(scope="module")
def rve():
    """Glass/epoxy RVE of notebooks/mechanics/lin-elastic_strain.ipynb and its pure-strain solve."""
    phase_np, n_rve, L_rve, _ = make_square_composite_rve(phi=0.5, r_fiber=0.005, dx=0.0002, N_min=32, nz=10)
    dx_rve = tuple(Li / ni for Li, ni in zip(L_rve, n_rve))
    matrix = LinearElasticIsotropic(E=3.0e3, nu=0.35, name="epoxy matrix")
    fiber = LinearElasticIsotropic(E=70.0e3, nu=0.20, name="glass fiber")
    C = assemble_C_field([matrix, fiber], jnp.array(phase_np.reshape(-1)))
    green = GreenOperatorWillot(n_rve, L_rve, 0.5 * (matrix.lam + fiber.lam), 0.5 * (matrix.mu + fiber.mu), dx_rve)
    solution = solve_lippmann_schwinger(n_rve, C, green, eps_bar, None, toler_lin=1e-6, maxiter=1000)
    return n_rve, L_rve, C, green, solution


@pytest.mark.parametrize("scheme", SCHEMES)
def test_invariants(scheme):
    green_op = SCHEMES[scheme]
    eps, _, delta, status = solve_lippmann_schwinger(n, C_field, green_op, eps_bar, None, 1e-8, 1000)
    assert bool(status.converged)
    assert jnp.allclose(jnp.mean(eps, axis=-1), eps_bar, atol=1e-10)
    gamma0 = Gamma0Operator(n, green_op)
    Adelta = gamma0(ddot42(C_field, delta)).reshape(-1)
    b = -gamma0(ddot42(C_field, jnp.broadcast_to(eps_bar[:, :, None], (3, 3, Nv)))).reshape(-1)
    assert float(jnp.linalg.norm(Adelta - b) / jnp.linalg.norm(b)) < 1e-7


def test_composite_tau_xy(rve):
    *_, (eps, sigma, delta, status) = rve
    assert bool(status.converged)
    assert abs(float(jnp.mean(sigma[1, 0])) - 7.625369073063829) < 1e-6


def test_solver_class_matches_function(rve):
    n_rve, _, C, green, (eps, sigma, delta, status) = rve
    result = LippmannSchwingerSolver(n_rve, green, toler_lin=1e-6, maxiter=1000).solve(C, eps_bar)
    # allclose: two independent CG solves are not bit-identical on a multi-threaded CPU
    assert bool(result.converged) == bool(status.converged)
    assert jnp.allclose(result.grad, eps, atol=1e-12)
    assert jnp.allclose(result.flux, sigma, atol=1e-8)
    assert jnp.allclose(result.delta, delta, atol=1e-12)


def test_mixed_bc_homogeneous_closed_form():
    n_h, L_h = (16, 16, 16), (1.0, 1.0, 1.0)
    mat = LinearElasticIsotropic(E=200e3, nu=0.3, name="steel")
    C = assemble_C_field([mat], jnp.zeros(int(np.prod(n_h)), dtype=int))
    green = GreenOperatorWillot(n_h, L_h, mat.lam, mat.mu, tuple(Li / ni for Li, ni in zip(L_h, n_h)))
    _, sigma, _, eps_bar_out, status, _ = solve_lippmann_schwinger_mixed_bc(
        n_h, C, green, control_u, jnp.zeros((3, 3)), stress_goal_u,
        toler_lin=1e-10, maxiter=2000, toler_outer=1e-8, maxiter_outer=50)
    assert bool(status.converged)
    assert abs(float(eps_bar_out[0, 0]) - sigma_11_goal / mat.E) < 1e-8
    assert abs(float(eps_bar_out[1, 1]) + mat.nu * sigma_11_goal / mat.E) < 1e-8
    assert abs(float(jnp.mean(sigma[0, 0])) - sigma_11_goal) < 1e-6


def test_mixed_bc_composite_matches_displacement(rve):
    # Loose toler_outer: the outer correction uses a fixed reference stiffness,
    # so it converges linearly (~0.8/iteration at this ~23x contrast); 1e-2 is
    # far tighter than the 10% cross-formulation tolerance.
    n_rve, L_rve, C, green, _ = rve
    _, _, _, eps_bar_ls, status, _ = solve_lippmann_schwinger_mixed_bc(
        n_rve, C, green, control_u, jnp.zeros((3, 3)), stress_goal_u,
        toler_lin=1e-6, maxiter=2000, toler_outer=1e-2, maxiter_outer=60)
    _, _, _, eps_bar_disp, _ = solve_displacement_based(
        n_rve, C, build_freq_grid(n_rve, L_rve), jnp.zeros((3, 3)), control_u, stress_goal_u,
        toler_lin=1e-6, maxiter=2000)
    assert bool(status.converged)
    assert float(jnp.max(jnp.abs(eps_bar_ls - eps_bar_disp))) / float(jnp.max(jnp.abs(eps_bar_disp))) < 0.10


def test_mixed_bc_zero_target_converges():
    # eps_11 strain-controlled and nonzero, so the mean stress is nonzero while
    # the target on the stress-controlled yy, zz is exactly zero
    _, sigma, _, _, status, n_iter = solve_lippmann_schwinger_mixed_bc(
        n, C_field, SCHEMES["willot"], ((0, 0, 0), (0, 1, 0), (0, 0, 1)),
        jnp.zeros((3, 3)).at[0, 0].set(1.0e-3), jnp.zeros((3, 3)),
        toler_lin=1e-8, maxiter=2000, toler_outer=1e-6, maxiter_outer=50)
    sigma_mean = jnp.mean(sigma, axis=-1)
    assert bool(status.converged), f"n_iter_outer={n_iter}"
    scale = abs(float(sigma_mean[0, 0]))
    assert abs(float(sigma_mean[1, 1])) / scale < 1e-4
    assert abs(float(sigma_mean[2, 2])) / scale < 1e-4


def test_mixed_bc_anisotropic_converges():
    # interface normal to z, not the loaded x (clear of the sharp-interface
    # checkerboard of notes/controll.md)
    n_a, L_a = (8, 8, 8), (1.0, 1.0, 1.0)
    phase = np.zeros(n_a, dtype=int)
    phase[:, :, n_a[2] // 2:] = 1
    materials = [
        LinearElasticIsotropic(E=3.76e3, nu=0.39, name="epoxy matrix"),
        TransverseIsotropic(E_L=234000.0, E_T=15000.0, G_LT=15000.0, nu_LT=0.20, G_TT=7000.0, name="carbon fiber"),
    ]
    C = assemble_C_field(materials, jnp.array(phase.reshape(-1)))
    green = build_reference_green_operator(n_a, L_a, materials, scheme="rotated")
    control = ((0, 0, 0), (0, 1, 0), (0, 0, 1))
    eps_guess = jnp.zeros((3, 3)).at[0, 0].set(1.0e-3)

    _, _, _, eps_bar_ls, status, n_iter = solve_lippmann_schwinger_mixed_bc(
        n_a, C, green, control, eps_guess, jnp.zeros((3, 3)),
        toler_lin=1e-6, maxiter=2000, toler_outer=1e-4, maxiter_outer=100)
    assert bool(status.converged), f"n_iter_outer={n_iter}, eps_bar={np.asarray(eps_bar_ls).tolist()}"
    assert bool(jnp.all(jnp.abs(eps_bar_ls) < 1.0))

    _, _, _, eps_bar_disp, status_disp = solve_displacement_based(
        n_a, C, build_freq_grid(n_a, L_a), eps_guess, control, jnp.zeros((3, 3)), toler_lin=1e-6, maxiter=2000)
    assert bool(status_disp.converged)
    assert float(jnp.max(jnp.abs(eps_bar_ls - eps_bar_disp))) / float(jnp.max(jnp.abs(eps_bar_disp))) < 0.10


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
