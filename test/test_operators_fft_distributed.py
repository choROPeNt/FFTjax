"""
``operators.fft_distributed`` (pfft3d / pifft3d under shard_map) and the
``solvers.slabs`` layout against the single-device ``jnp.fft.fftn``/``ifftn``.

JAX fixes the device count at the first ``import jax`` of the process. Run on
its own, this file sets it from ``DEVICES`` (default 4); inside the full
``pytest test/`` sweep the count is whatever utils.precision set first
(FFTJAX_CPU_DEVICES, auto: up to 8 CPU devices), and the multi-device tests
skip, rather than pass on one device, when it is below ``DEVICES``:

    DEVICES=2 python -m pytest test/test_operators_fft_distributed.py -v

The same algorithm computed two ways, so they must agree near machine precision.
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

from jax.sharding import PartitionSpec as P

from fftjax.operators.fft_distributed import AXIS, pfft3d, pifft3d, x_slab_shard_map
from fftjax.solvers.slabs import run_on_slabs

# N[0] and N[1] must both be divisible by N_DEVICES -- scale the grid with
# it so any DEVICES value stays valid.
N = (2 * N_DEVICES, 2 * N_DEVICES, 8)


def _require_fake_devices():
    if jax.local_device_count() < N_DEVICES:
        pytest.skip(
            f"need {N_DEVICES} local devices (got {jax.local_device_count()}) -- "
            "XLA_FLAGS device count must be set before the first `import jax` in "
            "this process; run this file on its own, not inside the full `pytest test/` sweep"
        )


def _on_slabs(fn, x):
    """fn on each device's x-slab of a (nx, ny, nz) grid, under shard_map."""
    return x_slab_shard_map(fn, N_DEVICES, in_specs=P(AXIS), out_specs=P(AXIS))(x)


def test_pfft3d_matches_fftn():
    _require_fake_devices()
    x = jnp.asarray(np.random.default_rng(0).standard_normal(N))
    got = _on_slabs(lambda s: pfft3d(s, AXIS), x)
    np.testing.assert_allclose(np.asarray(got), np.asarray(jnp.fft.fftn(x)), atol=1e-9, rtol=1e-9)


def test_pifft3d_matches_ifftn():
    _require_fake_devices()
    rng = np.random.default_rng(1)
    x = jnp.asarray(rng.standard_normal(N) + 1j * rng.standard_normal(N))
    got = _on_slabs(lambda s: pifft3d(s, AXIS), x)
    np.testing.assert_allclose(np.asarray(got), np.asarray(jnp.fft.ifftn(x)), atol=1e-9, rtol=1e-9)


def test_round_trip_recovers_input():
    _require_fake_devices()
    x = jnp.asarray(np.random.default_rng(2).standard_normal(N))
    got = _on_slabs(lambda s: pifft3d(pfft3d(s, AXIS), AXIS), x)
    np.testing.assert_allclose(np.asarray(got.real), np.asarray(x), atol=1e-9, rtol=1e-9)
    np.testing.assert_allclose(np.asarray(got.imag), 0.0, atol=1e-9)


@pytest.mark.parametrize("n_devices", [1, N_DEVICES])
def test_run_on_slabs_fft_matches_fftn(n_devices):
    """Slab.fft / Slab.ifft on a flat (3, Nv) field, the solvers' convention."""
    if n_devices > 1:
        _require_fake_devices()
    rng = np.random.default_rng(3)
    Nv = int(np.prod(N))
    x = jnp.asarray(rng.standard_normal((3, Nv)))

    def body(v, slab):
        vh = slab.fft(v)
        return vh, slab.ifft(vh)

    xh, back = run_on_slabs(body, N, n_devices, (x,), in_ndims=(2,), out_ndims=(2, 2))
    expected = jnp.fft.fftn(x.reshape(3, *N), axes=(-3, -2, -1)).reshape(3, Nv)
    np.testing.assert_allclose(np.asarray(xh), np.asarray(expected), atol=1e-9, rtol=1e-9)
    np.testing.assert_allclose(np.asarray(back), np.asarray(x), atol=1e-12)
    assert len(xh.sharding.device_set) == n_devices


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
