"""
solvers.krylov.bicgstab.bicgstab_solve

1. Non-symmetric dense systems: converges to the direct solution, with and
   without preconditioner, from zero and nonzero start.
2. Implicit gradient w.r.t. b and through A's matvec against the dense
   solve's (non-symmetric A: the transpose solve must really use A^T).
3. Drop-in in the Newton solver on a non-associated Drucker-Prager matrix
   (non-symmetric tangent): same homogenized response as CG.
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import sys
sys.path.insert(0, "src")

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fftjax.solvers.krylov.bicgstab import bicgstab_solve

jax.config.update("jax_enable_x64", True)


def nonsym(rng, nn, skew=0.5):
    """Well-conditioned non-symmetric matrix: SPD part plus a skew part."""
    q, _ = np.linalg.qr(rng.standard_normal((nn, nn)))
    S = (q * np.linspace(1.0, 50.0, nn)) @ q.T
    K = rng.standard_normal((nn, nn))
    return jnp.asarray(S + skew * 5.0 * (K - K.T))


@pytest.mark.parametrize("precondition", [False, True])
@pytest.mark.parametrize("nonzero_start", [False, True])
def test_matches_direct_solve(precondition, nonzero_start):
    rng = np.random.default_rng(0)
    A = nonsym(rng, 80)
    assert float(jnp.max(jnp.abs(A - A.T))) > 1.0
    b = jnp.asarray(rng.standard_normal(80))
    M = (lambda v: v / jnp.diag(A)) if precondition else None
    x0 = jnp.asarray(rng.standard_normal(80)) if nonzero_start else jnp.zeros(80)
    x, st = jax.jit(lambda b, x0: bicgstab_solve(lambda v: A @ v, b, x0, 1e-10, 500, M=M))(b, x0)
    x_ref = jnp.linalg.solve(A, b)
    assert bool(st.converged), st
    assert float(st.residual) <= 1e-10
    assert 0 < int(st.iterations) < 160  # around n = 80; the exact count is platform-dependent
    assert float(jnp.linalg.norm(x - x_ref) / jnp.linalg.norm(x_ref)) < 1e-8


def test_zero_rhs():
    A = nonsym(np.random.default_rng(1), 20)
    x, st = bicgstab_solve(lambda v: A @ v, jnp.zeros(20), jnp.zeros(20), 1e-10, 100)
    assert bool(st.converged) and int(st.iterations) == 0
    assert float(jnp.max(jnp.abs(x))) == 0.0


def test_gradient_matches_dense():
    rng = np.random.default_rng(2)
    A0 = nonsym(rng, 40)
    b0 = jnp.asarray(rng.standard_normal(40))
    w = jnp.asarray(rng.standard_normal(40))   # linear functional: no masking by symmetry
    s0 = 0.3

    def loss_it(b, s):
        x, _ = bicgstab_solve(lambda v: A0 @ v + s * v, b, jnp.zeros_like(b), 1e-13, 400)
        return jnp.dot(w, x) + 0.1 * jnp.dot(x, x)

    def loss_ref(b, s):
        x = jnp.linalg.solve(A0 + s * jnp.eye(40), b)
        return jnp.dot(w, x) + 0.1 * jnp.dot(x, x)

    gb, gs = jax.grad(loss_it, argnums=(0, 1))(b0, s0)
    gb_r, gs_r = jax.grad(loss_ref, argnums=(0, 1))(b0, s0)
    assert float(jnp.linalg.norm(gb - gb_r) / jnp.linalg.norm(gb_r)) < 1e-8
    assert abs(float(gs - gs_r)) / abs(float(gs_r)) < 1e-8


def test_newton_drop_in_non_associated_dp():
    from fftjax.generation.rve import make_square_composite_rve
    from fftjax.materialmodels.assembly import assemble_local_update
    from fftjax.materialmodels.elastic.isotropic import LinearElasticIsotropic
    from fftjax.materialmodels.inelastic.plasticity_drucker_prager import DruckerPrager
    from fftjax.operators.green import build_freq_grid
    from fftjax.solvers.elliptic.vector.displacement_based_nonlinear import (
        solve_displacement_based_nonlinear)

    phase_np, n, L, _ = make_square_composite_rve(phi=0.5, r_fiber=0.005, dx=0.0002, N_min=16, nz=1)
    phase = jnp.array(phase_np.reshape(-1))
    xi_flat = build_freq_grid(n, L)
    materials = [DruckerPrager(E=3.76e3, nu=0.39, sigma_y0=56.1, H=1.0e3, a_f=0.13, a_g=0.05, name="m"),
                 LinearElasticIsotropic(E=70.0e3, nu=0.20, name="f")]
    local_update, state0 = assemble_local_update(materials, phase)
    eps_bar = jnp.zeros((3, 3)).at[0, 0].set(0.02)
    out = {}
    for solver in ("cg", "bicgstab"):
        _, sigma, (_, alpha), converged, n_iter = solve_displacement_based_nonlinear(
            n, xi_flat, eps_bar, local_update, state0, toler_lin=1e-8, maxiter_lin=2000,
            toler_nr=1e-8, maxiter_nr=50, linear_solver=solver)
        assert converged, solver
        out[solver] = (jnp.mean(sigma, axis=-1), alpha)
    assert float(jnp.max(out["cg"][1])) > 0.0, "load must reach plasticity"
    s_cg, s_bi = out["cg"][0], out["bicgstab"][0]
    assert float(jnp.max(jnp.abs(s_cg - s_bi)) / jnp.max(jnp.abs(s_cg))) < 1e-6
