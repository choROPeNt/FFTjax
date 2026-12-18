"""
Strain-energy splits (materialmodels/phasefield/splits.py) and the per-phase
driving force (materialmodels.assembly.assemble_pff_driving_force).

1. Miehe stress = g (lam <tr>_+ I + 2 mu eps_+) + lam <tr>_- I + 2 mu eps_-
   (FFTMAD_fork umat_pff_small, PSICASE 1); tangent = central differences.
2. Both splits: finite stress/tangent at repeated principal strains, and at
   d = 0 the elastic tangent exactly -- also at tr eps = 0 and eps = 0.
3. Miehe: hydrostatic compression undegraded at d = 1, uniaxial tension degraded.
4. The driving force takes each phase's own split.
"""

import sys
sys.path.insert(0, "src")

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fftjax.materialmodels.assembly import assemble_pff_driving_force
from fftjax.materialmodels.elastic.isotropic import LinearElasticIsotropic
from fftjax.materialmodels.phasefield.isotropic import PhaseFieldIsotropic
from fftjax.materialmodels.phasefield.splits import get_split

E, NU = 210e3, 0.3
LAM = E * NU / ((1 + NU) * (1 - 2 * NU))
MU = E / (2 * (1 + NU))
I = np.eye(3)
C_EL = (LAM * np.einsum("ij,kl->ijkl", I, I)
        + MU * (np.einsum("ik,jl->ijkl", I, I) + np.einsum("il,jk->ijkl", I, I)))

DEGENERATE = {
    "zero":        np.zeros((3, 3)),
    "uniaxial":    np.diag([1e-3, 0.0, 0.0]),
    "equibiaxial": np.diag([1e-3, 1e-3, -2e-4]),
    "hydrostatic": 1e-3 * I,
    "pure_shear":  np.array([[0.0, 1e-3, 0.0], [1e-3, 0.0, 0.0], [0.0, 0.0, 0.0]]),
    "plane":       np.array([[1e-3, 2e-4, 0.0], [2e-4, -5e-4, 0.0], [0.0, 0.0, 0.0]]),
}


def _miehe_stress_ref(eps, d):
    w, V = np.linalg.eigh(eps)
    tr = np.trace(eps)
    ep, em = (V * np.maximum(w, 0)) @ V.T, (V * np.minimum(w, 0)) @ V.T
    g = (1 - d) ** 2
    return g * (LAM * max(tr, 0) * I + 2 * MU * ep) + LAM * min(tr, 0) * I + 2 * MU * em


def _psi(split, d):
    fn = get_split(split)

    def psi(eps):
        p, n = fn(eps, LAM, MU)
        return (1 - d) ** 2 * p + n
    return psi


def _tangent(split, eps, d):
    C = np.asarray(jax.jacfwd(jax.grad(_psi(split, d)))(jnp.asarray(eps)))
    return 0.5 * (C + C.transpose(0, 1, 3, 2))


def test_miehe_stress_and_tangent_random():
    rng = np.random.default_rng(0)
    d, h = 0.3, 1e-7
    for _ in range(30):
        a = rng.normal(scale=1e-3, size=(3, 3))
        eps = 0.5 * (a + a.T)
        sigma = np.asarray(jax.grad(_psi("miehe", d))(jnp.asarray(eps)))
        np.testing.assert_allclose(sigma, _miehe_stress_ref(eps, d), rtol=1e-10, atol=1e-8)
        C_fd = np.zeros((3, 3, 3, 3))
        for k in range(3):
            for l in range(3):
                dE = np.zeros((3, 3))
                dE[k, l] += 0.5 * h
                dE[l, k] += 0.5 * h
                C_fd[:, :, k, l] = (_miehe_stress_ref(eps + dE, d) - _miehe_stress_ref(eps - dE, d)) / (2 * h)
        C = _tangent("miehe", eps, d)
        assert np.max(np.abs(C - C_fd)) < 1e-5 * np.max(np.abs(C_fd))


@pytest.mark.parametrize("split", ["amor", "miehe"])
@pytest.mark.parametrize("case", list(DEGENERATE))
def test_degenerate_strains(split, case):
    eps = DEGENERATE[case]
    C_d = _tangent(split, eps, 0.5)
    assert np.isfinite(C_d).all()
    np.testing.assert_allclose(_tangent(split, eps, 0.0), C_EL, atol=1e-10 * np.max(C_EL))
    if split == "miehe":
        sigma = np.asarray(jax.grad(_psi("miehe", 0.5))(jnp.asarray(eps)))
        np.testing.assert_allclose(sigma, _miehe_stress_ref(eps, 0.5), atol=1e-8)


def test_miehe_compression_undegraded_tension_degraded():
    m = PhaseFieldIsotropic(E=E, nu=NU, Gc=2.7, k_res=1e-6, split="miehe")
    eps_c = jnp.asarray(-1e-3 * I)
    np.testing.assert_allclose(m.stress(eps_c, (), jnp.array(1.0))[0], m.stress(eps_c, (), jnp.array(0.0))[0], rtol=1e-12)
    eps_t = jnp.asarray(np.diag([1e-3, -NU * 1e-3, -NU * 1e-3]))
    s1, s0 = m.stress(eps_t, (), jnp.array(1.0))[0], m.stress(eps_t, (), jnp.array(0.0))[0]
    assert abs(float(s1[0, 0])) < 1e-3 * abs(float(s0[0, 0]))


def test_unknown_split():
    with pytest.raises(ValueError, match="unknown split"):
        PhaseFieldIsotropic(E=E, nu=NU, Gc=2.7, split="spectral")


def test_driving_force_per_phase_split():
    mats = [PhaseFieldIsotropic(E=E, nu=NU, Gc=2.7, split="miehe"),
            PhaseFieldIsotropic(E=E, nu=NU, Gc=2.7, split="amor"),
            LinearElasticIsotropic(E=E, nu=NU)]
    Nv = 9
    phase = jnp.array([0, 1, 2] * 3)
    rng = np.random.default_rng(1)
    a = rng.normal(scale=1e-3, size=(3, 3, Nv))
    eps = jnp.asarray(0.5 * (a + a.transpose(1, 0, 2)))
    psi = np.asarray(assemble_pff_driving_force(mats, phase)(eps))
    for v in range(Nv):
        split = ["miehe", "amor", "amor"][int(phase[v])]
        ref = float(get_split(split)(eps[:, :, v], LAM, MU)[0])
        assert abs(psi[v] - ref) <= 1e-9 * max(ref, 1.0)
    # the two splits really differ here, so a wrong dispatch would show
    assert not np.allclose(float(get_split("miehe")(eps[:, :, 0], LAM, MU)[0]),
                           float(get_split("amor")(eps[:, :, 0], LAM, MU)[0]))
