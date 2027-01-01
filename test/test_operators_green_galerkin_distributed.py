"""
Sharded apply of the closed-form Fourier operators (GreenOperatorBasic/Willot,
GalerkinProjector): ``op.shard`` + ``op.partition_spec`` under ``shard_map``
must reproduce the single-device ``op(x)``. The operators are pytrees whose
only per-voxel leaf is ``n_hat`` (3, Nv).

Same isolation caveat as the other ``dev_pmap`` tests: run standalone, not
inside the full ``pytest test/`` sweep. Fake device count via ``DEVICES``
(default 4):

    DEVICES=4 python -m pytest test/test_operators_green_galerkin_distributed.py -v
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

from fftjax.operators.fft_distributed import shard_x_slabs, spectral_slabs, x_slab_shard_map, x_slab_spec
from fftjax.operators.galerkin import GalerkinProjector
from fftjax.operators.green import GreenOperatorBasic, GreenOperatorWillot

N = (2 * N_DEVICES, 2 * N_DEVICES, 8)
L = (1.0, 1.0, 1.0)
LAM0, MU0 = 5.56e3, 8.33e3
DX = tuple(Li / ni for Li, ni in zip(L, N))

BUILDERS = {
    "green_basic":       lambda: GreenOperatorBasic(N, L, LAM0, MU0),
    "green_willot":      lambda: GreenOperatorWillot(N, L, LAM0, MU0, DX),
    "galerkin_standard": lambda: GalerkinProjector(N, L, scheme="standard"),
    "galerkin_rotated":  lambda: GalerkinProjector(N, L, scheme="rotated"),
}


@pytest.mark.parametrize("name", list(BUILDERS), ids=list(BUILDERS))
def test_sharded_apply_matches_single_device(name):
    if jax.local_device_count() < N_DEVICES:
        pytest.skip(f"need {N_DEVICES} local devices (got {jax.local_device_count()}); run standalone")
    op = BUILDERS[name]()
    Nh = op.n_hat.shape[-1]   # half-spectrum bins
    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.normal(size=(3, 3, Nh)) + 1j * rng.normal(size=(3, 3, Nh)))

    out = x_slab_shard_map(
        lambda op_local, x_local: op_local(x_local), N_DEVICES,
        in_specs=(op.partition_spec(), x_slab_spec(3)), out_specs=x_slab_spec(3),
    )(op.shard(N_DEVICES), shard_x_slabs(spectral_slabs(x, N, N_DEVICES), N_DEVICES))
    # Sharded, the operator and the field are both in the y-slab order of the spectrum.
    np.testing.assert_allclose(np.asarray(out), np.asarray(spectral_slabs(op(x), N, N_DEVICES)),
                               atol=1e-12, rtol=1e-12)


def test_jit_pytree_roundtrip():
    op = BUILDERS["green_willot"]()
    x = jnp.ones((3, 3, op.n_hat.shape[-1]), dtype=jnp.complex128)
    np.testing.assert_allclose(jax.jit(lambda o, v: o(v))(op, x), op(x), atol=1e-14)


if __name__ == "__main__":
    for name in BUILDERS:
        test_sharded_apply_matches_single_device(name)
    test_jit_pytree_roundtrip()
    print(f"ok -- backend={jax.default_backend()}  local_device_count={jax.local_device_count()}")
