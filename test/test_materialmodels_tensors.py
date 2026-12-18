"""
materialmodels.tensors and the elastic TransverseIsotropic: Voigt round trip,
symmetry checks, the isotropic limit, invariance under rotation about the
fiber axis, and rotation_from_direction([0, 0, 0]) = identity (read_vtu writes
zero directions outside a yarn's phase; a NaN there used to poison the
reference medium, see test_problems_elastic_ls_zero_orientation.py).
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
from fftjax.materialmodels.tensors import (
    is_major_symmetric,
    is_minor_symmetric,
    rotation_from_direction,
    tensor4_to_voigt,
    voigt_to_tensor4,
)

iso = LinearElasticIsotropic(E=210e3, nu=0.3)
trans = TransverseIsotropic(E_L=140e3, E_T=10e3, G_LT=5e3, nu_LT=0.3, nu_TT=0.4)
TENSORS = {"isotropic": iso, "transverse_isotropic": trans}


@pytest.mark.parametrize("name", TENSORS)
def test_voigt_roundtrip_and_symmetry(name):
    C4 = np.asarray(TENSORS[name].elastic_stiffness_tensor())
    C_voigt = tensor4_to_voigt(C4)
    assert np.max(np.abs(voigt_to_tensor4(C_voigt) - C4)) < 1e-8
    assert np.allclose(C_voigt, C_voigt.T)
    assert is_major_symmetric(C4) and is_minor_symmetric(C4)


def test_broken_minor_symmetry_is_caught():
    C4 = np.asarray(trans.elastic_stiffness_tensor()).copy()
    C4[0, 0, 1, 2] += 1.0
    assert not is_minor_symmetric(C4)


def test_isotropic_limit():
    E, nu = 210e3, 0.3
    G = E / (2.0 * (1.0 + nu))
    degenerate = TransverseIsotropic(E_L=E, E_T=E, G_LT=G, nu_LT=nu, nu_TT=nu)
    err = jnp.max(jnp.abs(degenerate.elastic_stiffness_tensor() - LinearElasticIsotropic(E=E, nu=nu).elastic_stiffness_tensor()))
    assert float(err) < 1e-6


def test_rotation_about_own_axis_is_invariant():
    C_ref = trans.elastic_stiffness_tensor()
    assert float(jnp.max(jnp.abs(trans.stiffness_tensor_rotated(jnp.array([0.0, 0.0, 1.0])) - C_ref))) < 1e-8
    assert float(jnp.max(jnp.abs(trans.stiffness_tensor_rotated(jnp.array([1.0, 0.0, 0.0])) - C_ref))) > 1.0


def test_zero_direction_is_identity():
    R = rotation_from_direction(jnp.array([0.0, 0.0, 0.0]))
    assert not bool(jnp.any(jnp.isnan(R)))
    assert jnp.allclose(R, jnp.eye(3))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
