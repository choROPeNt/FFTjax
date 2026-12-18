"""
solvers.elliptic.vector.displacement_based.solve_displacement_based.

1. Homogeneous, pure strain BC: same fields as solve_lippmann_schwinger.
2. Homogeneous, mixed BC (uniaxial stress): eps_11 = s/E, eps_22 = eps_33 = -nu s/E.
3. Smooth (band-limited) two-material blend, pure strain BC: agrees with
   Lippmann-Schwinger (with sharp interfaces the two discretizations differ
   by a few percent, which is not a bug).
4. Random sharp two-phase field, mixed BC: converges and hits the stress
   targets (the du<->sv coupling only exists for heterogeneous C; a sign
   error there made it diverge).
5. 45-degree layers, every component but eps_11 stress-free: sm2sv is the
   adjoint of sv2sm (keeps the bordered operator symmetric), the free
   stresses vanish and the layering shears the cell.
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import sys
sys.path.insert(0, "src")

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fftjax.materialmodels.elastic.isotropic import LinearElasticIsotropic
from fftjax.materialmodels.assembly import assemble_C_field
from fftjax.operators.green import build_freq_grid, GreenOperatorBasic
from fftjax.solvers.elliptic.vector.lippmann_schwinger import solve_lippmann_schwinger
from fftjax.solvers.elliptic.vector.displacement_based import solve_displacement_based
from fftjax.solvers.elliptic.vector.mixed_bc import _active_pairs, sm2sv, sv2sm

jax.config.update("jax_enable_x64", True)

n = (16, 16, 16)
L = (1.0, 1.0, 1.0)
Nv = int(np.prod(n))
xi_flat = build_freq_grid(n, L)
mat = LinearElasticIsotropic(E=210e3, nu=0.3, name="steel")
mat2 = LinearElasticIsotropic(E=70e3, nu=0.33, name="aluminum")
C_homog = assemble_C_field([mat], jnp.zeros(Nv, dtype=int))

STRAIN = ((0, 0, 0), (0, 0, 0), (0, 0, 0))
NORMAL_STRESS = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
eps_bar = jnp.zeros((3, 3)).at[0, 0].set(1.0e-3)
n_het = (8, 8, 8)
xi_het = build_freq_grid(n_het, L)


def test_homogeneous_matches_lippmann_schwinger():
    eps_ref, sigma_ref, _, _ = solve_lippmann_schwinger(
        n, C_homog, GreenOperatorBasic(n, L, mat.lam, mat.mu), eps_bar, toler_lin=1e-10, maxiter_lin=2000)
    eps_u, sigma_u, _, eps_bar_out, status = solve_displacement_based(
        n, C_homog, xi_flat, eps_bar, STRAIN, jnp.zeros((3, 3)), toler_lin=1e-10, maxiter_lin=2000)
    assert bool(status.converged)
    assert float(jnp.max(jnp.abs(eps_u - eps_ref))) < 1e-8
    assert float(jnp.max(jnp.abs(sigma_u - sigma_ref))) < 1e-4
    assert jnp.allclose(eps_bar_out, eps_bar)


def test_homogeneous_uniaxial_stress():
    s = 100.0
    _, sigma, _, eps_bar_out, status = solve_displacement_based(
        n, C_homog, xi_flat, jnp.zeros((3, 3)), NORMAL_STRESS, jnp.zeros((3, 3)).at[0, 0].set(s),
        toler_lin=1e-10, maxiter_lin=2000)
    assert bool(status.converged)
    assert abs(float(eps_bar_out[0, 0]) - s / mat.E) < 1e-8
    assert abs(float(eps_bar_out[1, 1]) + mat.nu * s / mat.E) < 1e-8
    assert abs(float(eps_bar_out[2, 2]) + mat.nu * s / mat.E) < 1e-8
    sigma_mean = jnp.mean(sigma, axis=-1)
    assert abs(float(sigma_mean[0, 0]) - s) < 1e-6
    assert abs(float(sigma_mean[1, 1])) < 1e-6


def test_smooth_blend_matches_lippmann_schwinger():
    xs = np.linspace(0.0, 1.0, n[0], endpoint=False)
    X = np.meshgrid(xs, xs, xs, indexing="ij")[0]
    w = jnp.asarray(0.5 + 0.5 * np.sin(2.0 * np.pi * X)).ravel()
    C = (jnp.einsum("ijkl,m->ijklm", mat.elastic_stiffness_tensor(), 1.0 - w)
         + jnp.einsum("ijkl,m->ijklm", mat2.elastic_stiffness_tensor(), w))
    green_op = GreenOperatorBasic(n, L, 0.5 * (mat.lam + mat2.lam), 0.5 * (mat.mu + mat2.mu))
    eps_ref, _, _, _ = solve_lippmann_schwinger(n, C, green_op, eps_bar, toler_lin=1e-12, maxiter_lin=3000)
    eps_u, _, _, _, status = solve_displacement_based(
        n, C, xi_flat, eps_bar, STRAIN, jnp.zeros((3, 3)), toler_lin=1e-12, maxiter_lin=3000)
    assert bool(status.converged)
    assert float(jnp.max(jnp.abs(eps_u - eps_ref))) / float(eps_bar[0, 0]) < 1e-3


def test_sharp_interfaces_mixed_bc():
    phase = jnp.array(np.random.default_rng(0).integers(0, 2, size=int(np.prod(n_het))))
    s = 50.0
    _, sigma, _, _, status = solve_displacement_based(
        n_het, assemble_C_field([mat, mat2], phase), xi_het, jnp.zeros((3, 3)), NORMAL_STRESS,
        jnp.zeros((3, 3)).at[0, 0].set(s), toler_lin=1e-8, maxiter_lin=500)
    assert bool(status.converged)
    sigma_mean = jnp.mean(sigma, axis=-1)
    assert abs(float(sigma_mean[0, 0]) - s) < 1e-4
    assert abs(float(sigma_mean[1, 1])) < 1e-4
    assert abs(float(sigma_mean[2, 2])) < 1e-4


def test_sm2sv_is_adjoint_of_sv2sm():
    # <sm2sv(S), v> == <S, sv2sm(v)>_F for any S: keeps the shear rows of the
    # bordered operator symmetric. The solves converge either way, so only this guards it.
    pairs = _active_pairs(((0, 1, 1), (1, 1, 1), (1, 1, 1)))
    rng = np.random.default_rng(1)
    S = jnp.array(rng.standard_normal((3, 3)))
    v = jnp.array(rng.standard_normal(len(pairs)))
    assert abs(float(jnp.dot(sm2sv(S, pairs), v) - jnp.sum(S * sv2sm(v, pairs)))) < 1e-12


def test_stress_controlled_shear():
    control = ((0, 1, 1), (1, 1, 1), (1, 1, 1))
    ix, iy, _ = np.meshgrid(*[np.arange(n_het[0])] * 3, indexing="ij")
    phase = jnp.array((((ix + iy) % 4) < 2).astype(int).ravel())          # 45-degree layers
    _, sigma, _, eps_bar_out, status = solve_displacement_based(
        n_het, assemble_C_field([mat, mat2], phase), xi_het, eps_bar, control, jnp.zeros((3, 3)),
        toler_lin=1e-10, maxiter_lin=2000)
    assert bool(status.converged)
    sigma_mean = jnp.mean(sigma, axis=-1)
    free = np.array(control, dtype=bool)
    assert float(jnp.max(jnp.abs(sigma_mean[free]))) < 1e-6 * abs(float(sigma_mean[0, 0]))
    assert abs(float(eps_bar_out[0, 1])) > 1e-5, "the layering must actually shear"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


def test_warm_start_same_solution_fewer_iterations():
    """u0 / eps_bar_free0 from a nearby problem (shears free too): same solution, less CG."""
    from fftjax.problems.utils.loadcases import free_surface_control
    phase = jnp.array(np.random.default_rng(0).integers(0, 2, size=int(np.prod(n_het))))
    C = assemble_C_field([mat, mat2], phase)
    control = free_surface_control(0, 0)
    kw: dict = dict(toler_lin=1e-7, maxiter_lin=1000, return_u=True)
    load = jnp.zeros((3, 3)).at[0, 0].set(1.0e-3)
    _, _, _, bar_1, st_1, u_1 = solve_displacement_based(n_het, C, xi_het, load, control, jnp.zeros((3, 3)), **kw)
    # Nearby problem: the load 2 % up.
    eps_c, _, _, bar_c, st_c, _ = solve_displacement_based(n_het, C, xi_het, 1.02 * load, control,
                                                           jnp.zeros((3, 3)), **kw)
    free = jnp.asarray(control, dtype=bar_1.dtype) * bar_1
    eps_w, _, _, bar_w, st_w, _ = solve_displacement_based(n_het, C, xi_het, 1.02 * load, control,
                                                           jnp.zeros((3, 3)), u0=u_1, eps_bar_free0=free, **kw)
    assert bool(st_c.converged) and bool(st_w.converged)
    assert int(st_w.iterations) < int(st_c.iterations)
    assert float(jnp.max(jnp.abs(eps_w - eps_c))) / float(jnp.max(jnp.abs(eps_c))) < 1e-4
    assert float(jnp.max(jnp.abs(bar_w - bar_c))) / float(jnp.max(jnp.abs(bar_c))) < 1e-4
    # The exact solution as the start: converged before the first iteration.
    _, _, _, _, st_0, _ = solve_displacement_based(n_het, C, xi_het, load, control, jnp.zeros((3, 3)),
                                                   u0=u_1, eps_bar_free0=free, **kw)
    assert int(st_0.iterations) <= 1
