"""
solvers/elliptic/vector/lippmann_schwinger.py.

1. Random heterogeneous stiffness, both Green's-operator schemes:
   mean(eps) = eps_bar exactly (Gamma0 is zero at DC, so CG never moves the
   mean), and the returned delta solves A(delta) = b (recomputed independently).
2. Glass/epoxy RVE (notebooks/mechanics/lin-elastic_strain.ipynb): tau_xy = 7.565405 MPa.
3. LippmannSchwingerSolver reproduces solve_lippmann_schwinger.
4. solve_lippmann_schwinger_mixed_bc (Michel et al 1999 outer loop):
   (a) homogeneous uniaxial stress: closed-form eps_bar;
   (b) composite RVE: within 10% of the displacement formulation;
   (c) zero stress target (free surface) still converges: the outer tolerance
       once scaled by |stress_goal|, which collapsed to its 1e-30 floor.
5. Transversely isotropic phase under mixed BC: the outer loop's default
   reference stiffness is the voxel-mean C, not the isotropized green_op
   medium (which made the undamped correction diverge to ~1e21).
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
from fftjax.materialmodels.elastic import TransverseIsotropic
from fftjax.materialmodels.elastic.isotropic import LinearElasticIsotropic
from fftjax.operators.general_functions import ddot42
from fftjax.operators.green import GreenOperatorBasic, GreenOperatorWillot, build_freq_grid, build_reference_green_operator
from fftjax.operators.projection import Gamma0Operator
from fftjax.solvers.elliptic.vector.displacement_based import solve_displacement_based
from fftjax.solvers.elliptic.vector.lippmann_schwinger import (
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
    solution = solve_lippmann_schwinger(n_rve, C, green, eps_bar, None, toler_lin=1e-6, maxiter_lin=1000)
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
    assert abs(float(jnp.mean(sigma[1, 0])) - 7.565404844648171) < 1e-6


def test_solver_class_matches_function(rve):
    n_rve, _, C, green, (eps, sigma, delta, status) = rve
    result = LippmannSchwingerSolver(n_rve, green, toler_lin=1e-6, maxiter_lin=1000).solve(C, eps_bar)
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
        toler_lin=1e-10, maxiter_lin=2000, toler_outer=1e-8, maxiter_outer=50)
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
        toler_lin=1e-6, maxiter_lin=2000, toler_outer=1e-2, maxiter_outer=60)
    _, _, _, eps_bar_disp, _ = solve_displacement_based(
        n_rve, C, build_freq_grid(n_rve, L_rve), jnp.zeros((3, 3)), control_u, stress_goal_u,
        toler_lin=1e-6, maxiter_lin=2000)
    assert bool(status.converged)
    assert float(jnp.max(jnp.abs(eps_bar_ls - eps_bar_disp))) / float(jnp.max(jnp.abs(eps_bar_disp))) < 0.10


def test_mixed_bc_zero_target_converges():
    # eps_11 strain-controlled and nonzero, so the mean stress is nonzero while
    # the target on the stress-controlled yy, zz is exactly zero
    _, sigma, _, _, status, n_iter = solve_lippmann_schwinger_mixed_bc(
        n, C_field, SCHEMES["willot"], ((0, 0, 0), (0, 1, 0), (0, 0, 1)),
        jnp.zeros((3, 3)).at[0, 0].set(1.0e-3), jnp.zeros((3, 3)),
        toler_lin=1e-8, maxiter_lin=2000, toler_outer=1e-6, maxiter_outer=50)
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
        toler_lin=1e-6, maxiter_lin=2000, toler_outer=1e-4, maxiter_outer=100)
    assert bool(status.converged), f"n_iter_outer={n_iter}, eps_bar={np.asarray(eps_bar_ls).tolist()}"
    assert bool(jnp.all(jnp.abs(eps_bar_ls) < 1.0))

    _, _, _, eps_bar_disp, status_disp = solve_displacement_based(
        n_a, C, build_freq_grid(n_a, L_a), eps_guess, control, jnp.zeros((3, 3)), toler_lin=1e-6, maxiter_lin=2000)
    assert bool(status_disp.converged)
    assert float(jnp.max(jnp.abs(eps_bar_ls - eps_bar_disp))) / float(jnp.max(jnp.abs(eps_bar_disp))) < 0.10


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


def test_warm_start_same_solution_fewer_iterations(rve):
    """delta0 from a nearby problem: same solution within toler_lin, fewer CG iterations."""
    n_rve, _, C, green, solution = rve
    eps_cold, _, delta_cold, st_cold = solution
    # Nearby problem: the load 2 % up (as one staggered sweep or outer correction changes it).
    eps_bar_2 = 1.02 * eps_bar
    eps_c, _, _, st_c = solve_lippmann_schwinger(n_rve, C, green, eps_bar_2, None, toler_lin=1e-6, maxiter_lin=1000)
    eps_w, _, _, st_w = solve_lippmann_schwinger(n_rve, C, green, eps_bar_2, None, toler_lin=1e-6, maxiter_lin=1000,
                                                 delta0=delta_cold)
    assert bool(st_w.converged)
    assert int(st_w.iterations) < int(st_c.iterations)
    scale = float(jnp.max(jnp.abs(eps_c)))
    assert float(jnp.max(jnp.abs(eps_w - eps_c))) / scale < 1e-4


def test_mixed_bc_warm_mode_matches_cold(rve):
    """Warm mode (delta0 given) reuses each outer correction's fluctuation: same result, less CG."""
    n_rve, _, C, green, _ = rve
    kw: dict = dict(toler_lin=1e-6, maxiter_lin=2000, toler_outer=1e-2, maxiter_outer=60)
    eps_c, _, _, bar_c, st_c, it_c = solve_lippmann_schwinger_mixed_bc(
        n_rve, C, green, control_u, jnp.zeros((3, 3)), stress_goal_u, **kw)
    eps_w, _, _, bar_w, st_w, it_w = solve_lippmann_schwinger_mixed_bc(
        n_rve, C, green, control_u, jnp.zeros((3, 3)), stress_goal_u, **kw,
        delta0=jnp.zeros_like(eps_c))
    assert bool(st_w.converged) and it_w == it_c
    assert int(st_w.iterations) < int(st_c.iterations)
    assert float(jnp.max(jnp.abs(bar_w - bar_c))) / float(jnp.max(jnp.abs(bar_c))) < 1e-4
    assert float(jnp.max(jnp.abs(eps_w - eps_c))) / float(jnp.max(jnp.abs(eps_c))) < 1e-3
    print(f"mixed BC outer {it_c}: CG cold {int(st_c.iterations)} -> warm {int(st_w.iterations)}")


def test_mixed_bc_anderson_outer_fewer_corrections(rve):
    """Anderson on the outer loop: same free strains, far fewer outer corrections."""
    n_rve, _, C, green, _ = rve
    kw: dict = dict(toler_lin=1e-7, maxiter_lin=2000, toler_outer=1e-4, maxiter_outer=200,
                    delta0=jnp.zeros((3, 3, int(np.prod(n_rve)))))
    _, s_p, _, bar_p, st_p, it_p = solve_lippmann_schwinger_mixed_bc(
        n_rve, C, green, control_u, jnp.zeros((3, 3)), stress_goal_u, **kw)
    _, s_a, _, bar_a, st_a, it_a = solve_lippmann_schwinger_mixed_bc(
        n_rve, C, green, control_u, jnp.zeros((3, 3)), stress_goal_u, **kw, accel_outer=True)
    assert bool(st_p.converged) and bool(st_a.converged)
    assert it_a <= 8 and it_a < it_p
    assert float(jnp.max(jnp.abs(bar_a - bar_p))) / float(jnp.max(jnp.abs(bar_p))) < 1e-3
    assert abs(float(jnp.mean(s_a[0, 0])) - sigma_11_goal) / sigma_11_goal < 2e-4
    print(f"outer corrections {it_p} -> {it_a}, CG {int(st_p.iterations)} -> {int(st_a.iterations)}")


def test_mixed_bc_anderson_outer_cracked_free_surfaces():
    """Free surfaces (shears stress-controlled too) on a cracked cell: the case the staggered
    snap step hands the outer loop. Anderson must reach the same free strains as Picard."""
    from fftjax.materialmodels.stiffness import PhaseStiffness
    from fftjax.problems.utils.loadcases import free_surface_control
    phase_np, n_c, L_c, _ = make_square_composite_rve(phi=0.4, r_fiber=0.005, dx=0.0005, N_min=24, nz=1)
    matrix = LinearElasticIsotropic(E=3.0e3, nu=0.35, name="matrix")
    fiber = LinearElasticIsotropic(E=70.0e3, nu=0.20, name="fiber")
    phase = jnp.array(phase_np.reshape(-1))
    # An inclined crack band through the matrix, residual stiffness 1e-4: couples tension and shear.
    ix, iy = np.meshgrid(np.arange(n_c[0]), np.arange(n_c[1]), indexing="ij")
    band = (np.abs(ix - n_c[0] // 2 - (iy - n_c[1] // 2) // 3) <= 1) & (phase_np.reshape(n_c[:2]) == 0)
    scale = jnp.asarray(np.where(band, 1.0e-4, 1.0).reshape(-1))
    C = PhaseStiffness.from_tensors([matrix.elastic_stiffness_tensor(), fiber.elastic_stiffness_tensor()],
                                    phase, scale=scale)
    green = build_reference_green_operator(n_c, L_c, [matrix, fiber])
    control = free_surface_control(0, 0)
    eps_load = jnp.zeros((3, 3)).at[0, 0].set(5.0e-3)
    kw: dict = dict(toler_lin=1e-4, maxiter_lin=1000, toler_outer=1e-4, maxiter_outer=300,
                    delta0=jnp.zeros((3, 3, int(np.prod(n_c)))))
    _, s_p, _, bar_p, st_p, it_p = solve_lippmann_schwinger_mixed_bc(
        n_c, C, green, control, eps_load, jnp.zeros((3, 3)), **kw)
    _, s_a, _, bar_a, st_a, it_a = solve_lippmann_schwinger_mixed_bc(
        n_c, C, green, control, eps_load, jnp.zeros((3, 3)), **kw, accel_outer=True)
    print(f"cracked, free surfaces: outer {it_p} -> {it_a}, CG {int(st_p.iterations)} -> {int(st_a.iterations)}, "
          f"converged {bool(st_p.converged)} / {bool(st_a.converged)}")
    assert bool(st_p.converged) and bool(st_a.converged)
    assert it_a < it_p
    assert float(jnp.max(jnp.abs(bar_a - bar_p))) / float(jnp.max(jnp.abs(bar_p))) < 1e-2
