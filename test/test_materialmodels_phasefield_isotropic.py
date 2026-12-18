"""
PhaseFieldIsotropic (materialmodels/phasefield/isotropic.py): autodiff Amor-split AT2 material.

1. d = 0 reproduces the elastic stress and stiffness.
2. Hydrostatic compression: stress and bulk modulus (C_iijj = 9K) identical at
   d = 0 and d = 1, unlike degrade_stiffness_field's uniform degradation. The
   shear block may differ: Amor puts all deviatoric energy in psi_pos.
3. Hydrostatic tension at d = 1 is degraded to ~k_res.
4. psi_pos equals driving_force.strain_energy_split, for both splits.
5. The autodiff tangent matches central differences away from the tr(eps) = 0
   kink (<x>_+ has a discontinuous second derivative there).
"""

import sys
sys.path.insert(0, "src")

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)
import jax.numpy as jnp
import numpy as np
import pytest

from fftjax.materialmodels.phasefield.isotropic import PhaseFieldIsotropic
from fftjax.materialmodels.phasefield.degradation import degrade_stiffness_field
from fftjax.materialmodels.phasefield.driving_force import strain_energy_split

mat = PhaseFieldIsotropic(E=3.0e3, nu=0.35, Gc=1.0e-3, k_res=1e-6, name="epoxy")
C_elastic = mat.elastic_stiffness_tensor()


def test_undamaged_limit():
    eps = jnp.array([[1.0e-3, 2.0e-4, 0.0], [2.0e-4, -5.0e-4, 0.0], [0.0, 0.0, 3.0e-4]])
    sigma, C, _ = mat.stress_and_tangent(eps, (), jnp.array(0.0))
    assert float(jnp.max(jnp.abs(sigma - jnp.einsum("ijkl,kl->ij", C_elastic, eps)))) < 1e-9
    assert float(jnp.max(jnp.abs(C - C_elastic))) < 1e-9


def test_compression_not_degraded():
    eps = jnp.diag(jnp.array([-2.0e-3, -2.0e-3, -2.0e-3]))
    sigma_0, C_0, _ = mat.stress_and_tangent(eps, (), jnp.array(0.0))
    sigma_1, C_1, _ = mat.stress_and_tangent(eps, (), jnp.array(1.0))
    assert float(jnp.max(jnp.abs(sigma_1 - sigma_0))) < 1e-9
    assert abs(float(jnp.einsum("iijj->", C_1)) - float(jnp.einsum("iijj->", C_0))) / 9.0 < 1e-6
    # the uniform degradation does change the compressive stress
    C_uniform = degrade_stiffness_field(C_elastic[..., None], jnp.array([1.0]), k=mat.k_res)[..., 0]
    diff = jnp.einsum("ijkl,kl->ij", C_uniform - C_elastic, eps)
    assert float(jnp.max(jnp.abs(diff))) > 1.0


def test_tension_degraded():
    eps = jnp.diag(jnp.array([2.0e-3, 2.0e-3, 2.0e-3]))
    sigma_0, _, _ = mat.stress_and_tangent(eps, (), jnp.array(0.0))
    psi_pos = mat.psi_split(eps)[0]
    sigma_1, _, _ = mat.stress_and_tangent(eps, (), jnp.array(1.0))
    assert float(jnp.max(jnp.abs(sigma_1)) / jnp.max(jnp.abs(sigma_0))) < 1e-4
    assert float(psi_pos) > 0.0


@pytest.mark.parametrize("split", ["amor", "miehe"])
def test_psi_pos_matches_strain_energy_split(split):
    m = PhaseFieldIsotropic(E=3.0e3, nu=0.35, Gc=1.0e-3, k_res=1e-6, split=split)
    rng = np.random.default_rng(0)
    for _ in range(20):
        eps = jnp.array(rng.normal(scale=1.0e-3, size=(3, 3)))
        psi_pos = m.psi_split(0.5 * (eps + eps.T))[0]
        psi_ref, _ = strain_energy_split((0.5 * (eps + eps.T))[:, :, None],
                                         jnp.array([m.lam]), jnp.array([m.mu]), split)
        assert float(jnp.abs(psi_pos - psi_ref[0])) < 1e-10


def test_tangent_matches_finite_differences():
    eps = jnp.array([[1.5e-3, 3.0e-4, -2.0e-4], [3.0e-4, 8.0e-4, 1.0e-4], [-2.0e-4, 1.0e-4, 6.0e-4]])
    d = jnp.array(0.4)
    assert abs(float(jnp.trace(eps))) > 1.0e-4, "probe must be away from the tr(eps) = 0 kink"
    _, C_ad, _ = mat.stress_and_tangent(eps, (), d)
    h = 1.0e-6
    for i in range(3):
        for j in range(3):
            de = jnp.zeros((3, 3)).at[i, j].set(h)
            col = (mat.stress_and_tangent(eps + de, (), d)[0] - mat.stress_and_tangent(eps - de, (), d)[0]) / (2.0 * h)
            assert float(jnp.max(jnp.abs(C_ad[:, :, i, j] - col)) / jnp.max(jnp.abs(col))) < 1e-4


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
