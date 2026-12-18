"""
materialmodels.thermal.transverse_isotropic.ThermalConductivityTransverseIsotropic:
reference frame, rotation onto the axes, isotropic limit, invariance about the
fiber axis, and the per-voxel orientation field.
"""

import sys
sys.path.insert(0, "src")

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)
import jax.numpy as jnp
import numpy as np
import pytest

from fftjax.materialmodels.thermal.isotropic import ThermalConductivityIsotropic
from fftjax.materialmodels.thermal.transverse_isotropic import ThermalConductivityTransverseIsotropic

k_L, k_T = 5.0, 1.0
trans = ThermalConductivityTransverseIsotropic(k_L=k_L, k_T=k_T, name="carbon fiber")
K_ref = np.asarray(trans.conductivity_tensor())
K_x = np.asarray(trans.conductivity_tensor_rotated(jnp.array([1.0, 0.0, 0.0])))


def test_reference_frame():
    assert np.allclose(K_ref, np.diag([k_T, k_T, k_L]))


def test_rotation_onto_axes():
    K_y = np.asarray(trans.conductivity_tensor_rotated(jnp.array([0.0, 1.0, 0.0])))
    assert np.allclose(K_x, np.diag([k_L, k_T, k_T]), atol=1e-10)
    assert np.allclose(K_y, np.diag([k_T, k_L, k_T]), atol=1e-10)


def test_isotropic_limit():
    degenerate = ThermalConductivityTransverseIsotropic(k_L=2.5, k_T=2.5, fiber_dir=[1.0, 1.0, 0.0])
    err = jnp.max(jnp.abs(degenerate.conductivity_tensor() - ThermalConductivityIsotropic(k=2.5).conductivity_tensor()))
    assert float(err) < 1e-10


def test_rotation_about_own_axis_is_invariant():
    K_rot = trans.conductivity_tensor_rotated(jnp.array([0.0, 0.0, 1.0]))
    assert float(jnp.max(jnp.abs(K_rot - K_ref))) < 1e-10
    assert float(np.max(np.abs(K_x - K_ref))) > 1.0


def test_per_voxel_field():
    orientations = jnp.array([[0.0, 1.0], [0.0, 0.0], [1.0, 0.0]])   # voxel 0: Z, voxel 1: X
    K_field = np.asarray(trans.conductivity_field_oriented(orientations))
    assert K_field.shape == (3, 3, 2)
    assert np.allclose(K_field[..., 0], K_ref, atol=1e-10)
    assert np.allclose(K_field[..., 1], K_x, atol=1e-10)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
