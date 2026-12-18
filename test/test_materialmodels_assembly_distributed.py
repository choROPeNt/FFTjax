"""
``materialmodels.assembly.assemble_C_field`` returns a compressed
PhaseStiffness (phase index, one Mandel matrix per phase, per-voxel fiber
direction for a per-voxel-oriented TransverseIsotropic). Checked:

1. ``.dense()`` equals the dense reference field (constant tensors gathered by
   phase, the oriented phase from ``stiffness_field_oriented``), and ``apply``
   equals ``ddot42`` with it.
2. Sharded ``apply`` (``shard`` + ``partition_spec`` under ``shard_map``)
   equals the single-device one -- what the solvers do with it.

Both for all-constant materials and with a per-voxel-oriented phase mixed in.
Same isolation caveat as the other ``dev_pmap`` tests: run standalone, not
inside the full ``pytest test/`` sweep. Fake device count via ``DEVICES``
(default 4):

    DEVICES=4 python -m pytest test/test_materialmodels_assembly_distributed.py -v
"""

import os

N_DEVICES = int(os.environ.get("DEVICES", "4"))
os.environ.setdefault("XLA_FLAGS", f"--xla_force_host_platform_device_count={N_DEVICES}")

import sys

sys.path.insert(0, "src")

import numpy as np
import pytest

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)
import jax
import jax.numpy as jnp

from fftjax.materialmodels.assembly import assemble_C_field
from fftjax.materialmodels.elastic.isotropic import LinearElasticIsotropic
from fftjax.materialmodels.elastic.transverse_isotropic import TransverseIsotropic
from fftjax.operators.fft_distributed import shard_x_slabs, x_slab_shard_map, x_slab_spec
from fftjax.operators.general_functions import ddot42

# N[0] and N[1] must both be divisible by N_DEVICES -- scale the grid with it.
N = (2 * N_DEVICES, 2 * N_DEVICES, 8)
Nv = int(np.prod(N))


def _build_case_constant():
    """Every material a constant (3,3,3,3) tensor."""
    rng = np.random.default_rng(0)
    phase = jnp.asarray(rng.integers(0, 2, size=Nv))
    matrix = LinearElasticIsotropic(E=3.0e3, nu=0.35, name="matrix")
    fiber = LinearElasticIsotropic(E=70.0e3, nu=0.20, name="fiber")
    return [matrix, fiber], phase


def _build_case_oriented():
    """A per-voxel-oriented TransverseIsotropic fiber, a constant-direction one, and a matrix."""
    rng = np.random.default_rng(1)
    phase = jnp.asarray(rng.integers(0, 3, size=Nv))
    matrix = LinearElasticIsotropic(E=3.0e3, nu=0.35, name="matrix")
    orientations = jnp.asarray(rng.normal(size=(3, Nv)))  # not pre-normalized, by design
    fiber = TransverseIsotropic(
        E_L=234000.0, E_T=15000.0, G_LT=15000.0, nu_LT=0.20, G_TT=7000.0,
        fiber_dir=orientations, name="fiber (per-voxel oriented)",
    )
    fiber_c = TransverseIsotropic(
        E_L=72000.0, E_T=10000.0, G_LT=5000.0, nu_LT=0.25, nu_TT=0.35,
        fiber_dir=jnp.array([1.0, 1.0, 0.0]), name="fiber (constant direction)",
    )
    return [matrix, fiber, fiber_c], phase


def _dense_reference(materials, phase):
    C = jnp.zeros((3, 3, 3, 3, Nv))
    for i, m in enumerate(materials):
        C_i = m.elastic_stiffness_tensor()
        C_i = C_i if C_i.ndim == 5 else C_i[..., None]
        C = jnp.where(phase == i, C_i, C)
    return C


CASES = [_build_case_constant, _build_case_oriented]
IDS = ["constant", "oriented"]


def _strain():
    e = jnp.asarray(np.random.default_rng(2).normal(size=(3, 3, Nv)))
    return 0.5 * (e + e.transpose(1, 0, 2))


@pytest.mark.parametrize("build_case", CASES, ids=IDS)
def test_matches_dense_reference(build_case):
    materials, phase = build_case()
    C = assemble_C_field(materials, phase)
    C_ref = _dense_reference(materials, phase)
    scale = float(jnp.max(jnp.abs(C_ref)))
    np.testing.assert_allclose(np.asarray(C.dense()), np.asarray(C_ref), atol=1e-12 * scale)
    eps = _strain()
    np.testing.assert_allclose(np.asarray(C.apply(eps)), np.asarray(ddot42(C_ref, eps)), atol=1e-12 * scale)
    np.testing.assert_allclose(np.asarray(C.mean()), np.asarray(C_ref.mean(-1)), atol=1e-12 * scale)


@pytest.mark.parametrize("build_case", CASES, ids=IDS)
def test_sharded_apply_matches_single_device(build_case):
    if jax.local_device_count() < N_DEVICES:
        pytest.skip(
            f"need {N_DEVICES} local devices (got {jax.local_device_count()}) -- "
            "XLA_FLAGS device count must be set before the first `import jax` in "
            "this process; run this file on its own, not inside the full `pytest test/` sweep"
        )
    materials, phase = build_case()
    C = assemble_C_field(materials, phase)
    eps = _strain()
    out = x_slab_shard_map(
        lambda C_local, e: C_local.apply(e), N_DEVICES,
        in_specs=(C.partition_spec(), x_slab_spec(3)), out_specs=x_slab_spec(3),
    )(C.shard(N_DEVICES), shard_x_slabs(eps, N_DEVICES))
    np.testing.assert_allclose(np.asarray(out), np.asarray(C.apply(eps)), rtol=1e-12, atol=1e-9)


if __name__ == "__main__":
    for build_case in CASES:
        test_matches_dense_reference(build_case)
        if jax.local_device_count() >= N_DEVICES:
            test_sharded_apply_matches_single_device(build_case)
    print(f"ok -- backend={jax.default_backend()}  local_device_count={jax.local_device_count()}")
