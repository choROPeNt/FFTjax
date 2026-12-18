"""
Solve-level regression: a per-voxel-oriented TransverseIsotropic whose
fiber_dir is exactly zero outside its own phase (read_vtu's convention).

rotation_from_direction once returned NaN for a zero direction; the
reference medium averaged that NaN in, CG exited at iteration 0 and both
Lippmann-Schwinger schemes returned eps = eps_bar everywhere (agreeing with
each other, up to ~3x off the displacement result). Now all three
formulations converge and agree within 1%, and the two schemes differ.
The unit-level check is in test_materialmodels_tensors.py.
"""

import sys
sys.path.insert(0, "src")

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)
import jax.numpy as jnp
import numpy as np
import pytest

from fftjax.generation.rve import make_random_composite_rve
from fftjax.materialmodels.elastic.isotropic import LinearElasticIsotropic
from fftjax.materialmodels.elastic.transverse_isotropic import TransverseIsotropic
from fftjax.problems.elastic import solve_elastic

RUNS = {
    "ls_rotated": ("lippmann_schwinger", "rotated"),
    "ls_standard": ("lippmann_schwinger", "standard"),
    "displacement": ("displacement", "rotated"),
}


@pytest.fixture(scope="module")
def E_eff():
    phase_np, n, L, _, _ = make_random_composite_rve(
        phi=0.35, r_fiber=0.0035, dx=0.0006, size_in_r=10, nz=1, K=15, seed=67)
    Nv = int(np.prod(n))
    phase = jnp.array(phase_np.reshape(-1))
    orientations = np.zeros((3, Nv))
    orientations[2, np.asarray(phase_np.reshape(-1)) == 1] = 1.0     # zero outside phase 1
    materials = [
        LinearElasticIsotropic(E=3.5e3, nu=0.35, name="epoxy matrix"),
        TransverseIsotropic(E_L=170.905e3, E_T=10.814e3, G_LT=6.9e3, nu_LT=0.245, G_TT=4.245e3,
                            fiber_dir=jnp.array(orientations), name="carbon fiber yarn"),
    ]
    eps_bar = jnp.zeros((3, 3)).at[0, 0].set(1.0e-3)

    out = {}
    for label, (formulation, scheme) in RUNS.items():
        sol = solve_elastic(n, L, phase, materials, eps_bar, formulation=formulation,
                            scheme=scheme, toler_lin=1e-4, maxiter_lin=1000)[0].solution
        assert bool(sol.converged), label
        assert not bool(jnp.any(jnp.isnan(sol.sigma))), label
        out[label] = float(jnp.mean(sol.sigma[0, 0]) / jnp.mean(sol.eps[0, 0]))
    return out


@pytest.mark.parametrize("label", ["ls_rotated", "ls_standard"])
def test_lippmann_schwinger_agrees_with_displacement(E_eff, label):
    ref = E_eff["displacement"]
    assert abs(E_eff[label] - ref) / ref < 0.01


def test_schemes_differ(E_eff):
    assert E_eff["ls_rotated"] != E_eff["ls_standard"], "bit-identical schemes are the bug's signature"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
