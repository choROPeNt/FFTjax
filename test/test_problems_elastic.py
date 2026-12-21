"""
problems.elastic.solve_elastic on the glass/epoxy RVE of
notebooks/mechanics/lin-elastic_strain.ipynb, through the full wiring layer.

1. lippmann_schwinger, rotated scheme: tau_xy = 7.565405 MPa.
2. Standard scheme converges to a finite result.
3. displacement and fourier_galerkin converge and agree with it within 10%
   (sharp interfaces: the formulations differ by a few percent).
4. Unknown formulation/scheme raise; lippmann_schwinger with all-zero control
   ignores a leftover (3, 3) stress_goal (it once reached the pure-strain
   solve as a per-voxel field and crashed).
5. fourier_galerkin mixed BC agrees with displacement mixed BC within 10%.
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import sys
sys.path.insert(0, "src")

from typing import cast

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)
import jax.numpy as jnp
import pytest

from fftjax.generation.rve import make_square_composite_rve
from fftjax.materialmodels.elastic.isotropic import LinearElasticIsotropic
from fftjax.problems.elastic import ElasticIncrement, solve_elastic

phase_np, n, L, _ = make_square_composite_rve(phi=0.5, r_fiber=0.005, dx=0.0002, N_min=32, nz=10)
phase = jnp.array(phase_np.reshape(-1))
materials = [
    LinearElasticIsotropic(E=3.0e3, nu=0.35, name="epoxy matrix"),
    LinearElasticIsotropic(E=70.0e3, nu=0.20, name="glass fiber"),
]
eps_bar = jnp.array([[0.0, 1.0e-3, 0.0], [1.0e-3, 0.0, 0.0], [0.0, 0.0, 0.0]])


def _solve(eps=eps_bar, **kw) -> ElasticIncrement:
    kw.setdefault("toler_lin", 1e-6)
    kw.setdefault("maxiter_lin", 2000)
    return cast(ElasticIncrement, solve_elastic(n, L, phase, materials, eps, **kw)[0].solution)


def _tau_xy(sol):
    return float(jnp.mean(sol.sigma[1, 0]))


@pytest.fixture(scope="module")
def sol_ls():
    return _solve(formulation="lippmann_schwinger", scheme="rotated", maxiter_lin=1000)


@pytest.fixture(scope="module")
def sol_disp():
    return _solve(formulation="displacement")


def test_lippmann_schwinger_reference_value(sol_ls):
    assert bool(sol_ls.converged)
    assert abs(_tau_xy(sol_ls) - 7.565404844648171) < 1e-6


def test_standard_scheme_converges():
    sol = _solve(formulation="lippmann_schwinger", scheme="standard")
    assert bool(sol.converged)
    assert jnp.all(jnp.isfinite(sol.sigma))


def test_displacement_agrees(sol_ls, sol_disp):
    assert bool(sol_disp.converged)
    assert jnp.allclose(sol_disp.eps_bar, eps_bar), "pure-strain BC: eps_bar passes through"
    assert abs(_tau_xy(sol_disp) - _tau_xy(sol_ls)) / abs(_tau_xy(sol_ls)) < 0.10


def test_fourier_galerkin_agrees(sol_ls, sol_disp):
    sol = _solve(formulation="fourier_galerkin", scheme="rotated")
    assert bool(sol.converged)
    assert jnp.allclose(sol.eps_bar, eps_bar), "pure-strain BC: eps_bar passes through"
    for ref in (sol_ls, sol_disp):
        assert abs(_tau_xy(sol) - _tau_xy(ref)) / abs(_tau_xy(ref)) < 0.10


def test_unknown_formulation_or_scheme_raises():
    with pytest.raises(ValueError):
        solve_elastic(n, L, phase, materials, eps_bar, formulation="bogus")
    with pytest.raises(ValueError):
        solve_elastic(n, L, phase, materials, eps_bar, scheme="bogus")


def test_zero_control_ignores_leftover_stress_goal(sol_ls):
    sol = _solve(formulation="lippmann_schwinger", scheme="rotated", maxiter_lin=1000,
                 control=((0, 0, 0), (0, 0, 0), (0, 0, 0)), stress_goal=jnp.zeros((3, 3)))
    assert bool(sol.converged)
    assert jnp.array_equal(sol.eps_bar, eps_bar)
    assert jnp.allclose(sol.sigma, sol_ls.sigma, atol=1e-8)


def test_fourier_galerkin_mixed_bc_agrees_with_displacement():
    kw = dict(control=((1, 0, 0), (0, 1, 0), (0, 0, 1)), stress_goal=jnp.zeros((3, 3)).at[0, 0].set(50.0))
    sol_fg = _solve(jnp.zeros((3, 3)), formulation="fourier_galerkin", scheme="rotated", **kw)
    sol_disp = _solve(jnp.zeros((3, 3)), formulation="displacement", **kw)
    assert bool(sol_fg.converged)
    diff = float(jnp.max(jnp.abs(sol_fg.eps_bar - sol_disp.eps_bar)))
    assert diff / float(jnp.max(jnp.abs(sol_disp.eps_bar))) < 0.10


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
