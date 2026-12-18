"""
operators.green.build_reference_green_operator: the isotropic projection of
the mean stiffness, with a per-voxel-oriented TransverseIsotropic (fiber_dir a
(3, Nv) field, as read_vtu gives it) averaged over voxels first through
PhaseStiffness.mean.
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import sys
sys.path.insert(0, "src")

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)
import jax.numpy as jnp
import numpy as np
import pytest

from fftjax.materialmodels.elastic.isotropic import LinearElasticIsotropic
from fftjax.materialmodels.elastic.transverse_isotropic import TransverseIsotropic
from fftjax.materialmodels.tensors import isotropic_equivalent_lame
from fftjax.operators.green import build_reference_green_operator

n = (4, 4, 4)
L = (1.0, 1.0, 1.0)
Nv = int(np.prod(n))
matrix = LinearElasticIsotropic(E=3.5e3, nu=0.35, name="epoxy matrix")


def _fiber(fiber_dir):
    return TransverseIsotropic(E_L=80.0e3, E_T=8.0e3, G_LT=4.0e3, nu_LT=0.25, G_TT=3.0e3,
                               fiber_dir=fiber_dir, name="glass fiber")


def _reference_lame(C_fiber_mean):
    return isotropic_equivalent_lame(jnp.mean(jnp.stack([matrix.elastic_stiffness_tensor(), C_fiber_mean]), axis=0))


@pytest.fixture(scope="module")
def green_scalar():
    return build_reference_green_operator(n, L, [matrix, _fiber([0.0, 0.0, 1.0])], scheme="rotated")


def test_constant_tensors(green_scalar):
    lam0, mu0 = _reference_lame(_fiber([0.0, 0.0, 1.0]).elastic_stiffness_tensor())
    assert jnp.allclose(green_scalar.lam0, lam0) and jnp.allclose(green_scalar.mu0, mu0)


def test_uniform_field_equals_scalar_direction(green_scalar):
    field = _fiber(jnp.tile(jnp.array([0.0, 0.0, 1.0])[:, None], (1, Nv)))
    green = build_reference_green_operator(n, L, [matrix, field], scheme="rotated")
    assert jnp.allclose(green.lam0, green_scalar.lam0, atol=1e-8)
    assert jnp.allclose(green.mu0, green_scalar.mu0, atol=1e-8)


def test_varying_field_is_voxel_mean_then_material_mean():
    theta = np.random.default_rng(0).uniform(0.0, 2.0 * np.pi, Nv)
    field = _fiber(jnp.array(np.stack([np.cos(theta), np.sin(theta), np.zeros(Nv)])))
    green = build_reference_green_operator(n, L, [matrix, field], scheme="rotated")
    lam0, mu0 = _reference_lame(jnp.mean(field.elastic_stiffness_tensor(), axis=-1))
    assert jnp.allclose(green.lam0, lam0, atol=1e-8)
    assert jnp.allclose(green.mu0, mu0, atol=1e-8)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
