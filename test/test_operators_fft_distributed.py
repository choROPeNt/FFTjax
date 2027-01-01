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

from fftjax.operators.fft import half_axis, rfftn_flat, spectral_shape
from fftjax.operators.fft_distributed import AXIS, pfft3d_flat, pifft3d_flat, spectral_slabs, x_slab_shard_map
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


def _half(xh_full, n):
    """Bins of a full spectrum (..., *n) that the half spectrum keeps."""
    a = half_axis(n)
    return jnp.take(xh_full, jnp.arange(n[a] // 2 + 1), axis=a - len(n))


# 3-D (half axis z) and 2-D (half axis y, padded for the exchange).
GRIDS = [N, (2 * N_DEVICES, 2 * N_DEVICES, 7), (2 * N_DEVICES, 3 * N_DEVICES, 1), (2 * N_DEVICES, 5 * N_DEVICES, 1)]


def _fwd(x, n):
    """Flat sharded spectrum of a real (*n) grid: the devices' y-slabs one after the other."""
    n_local = (n[0] // N_DEVICES,) + n[1:]
    return x_slab_shard_map(lambda s: pfft3d_flat(s, n_local, AXIS), N_DEVICES,
                            in_specs=P(AXIS), out_specs=P(AXIS))(x.ravel())


def _inv(xh_flat, n):
    n_local = (n[0] // N_DEVICES,) + n[1:]
    return x_slab_shard_map(lambda s: pifft3d_flat(s, n_local, AXIS), N_DEVICES,
                            in_specs=P(AXIS), out_specs=P(AXIS))(xh_flat)


@pytest.mark.parametrize("n", GRIDS)
def test_pfft3d_matches_fftn(n):
    """The sharded spectrum is the half spectrum of fftn in the ``spectral_slabs`` order."""
    _require_fake_devices()
    x = jnp.asarray(np.random.default_rng(0).standard_normal(n))
    expected = spectral_slabs(_half(jnp.fft.fftn(x), n).ravel(), n, N_DEVICES)
    got = np.asarray(_fwd(x, n))
    assert got.shape == expected.shape
    # The padded bins of a 2-D grid hold no data: compare where the reference has some.
    data = np.asarray(spectral_slabs(jnp.arange(int(np.prod(spectral_shape(n)))), n, N_DEVICES))
    first = np.unique(data, return_index=True)[1]
    np.testing.assert_allclose(got[first], np.asarray(expected)[first], atol=1e-9, rtol=1e-9)
    np.testing.assert_allclose(np.delete(got, first), 0.0, atol=1e-12)


@pytest.mark.parametrize("n", GRIDS)
def test_pifft3d_inverts_fftn(n):
    _require_fake_devices()
    x = jnp.asarray(np.random.default_rng(1).standard_normal(n))
    xh = spectral_slabs(_half(jnp.fft.fftn(x), n).ravel(), n, N_DEVICES)
    np.testing.assert_allclose(np.asarray(_inv(xh, n)), np.asarray(x).ravel(), atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("n", GRIDS)
def test_matches_single_device(n):
    """Same bins as operators.fft on one device, and the round trip is the identity."""
    _require_fake_devices()
    x = jnp.asarray(np.random.default_rng(2).standard_normal(n))
    got = _fwd(x, n)
    expected = spectral_slabs(rfftn_flat(x.ravel(), n), n, N_DEVICES)
    data = np.asarray(spectral_slabs(jnp.arange(int(np.prod(spectral_shape(n)))), n, N_DEVICES))
    first = np.unique(data, return_index=True)[1]
    np.testing.assert_allclose(np.asarray(got)[first], np.asarray(expected)[first], atol=1e-9, rtol=1e-9)
    np.testing.assert_allclose(np.asarray(_inv(got, n)), np.asarray(x).ravel(), atol=1e-12)


def test_spectral_slabs_keeps_dc_first():
    for n in GRIDS:
        idx = spectral_slabs(jnp.arange(int(np.prod(spectral_shape(n)))), n, N_DEVICES)
        assert int(idx[0]) == 0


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
    expected = _half(jnp.fft.fftn(x.reshape(3, *N), axes=(-3, -2, -1)), N).reshape(3, -1)
    if n_devices > 1:
        expected = spectral_slabs(expected, N, n_devices)
    np.testing.assert_allclose(np.asarray(xh), np.asarray(expected), atol=1e-9, rtol=1e-9)
    np.testing.assert_allclose(np.asarray(back), np.asarray(x), atol=1e-12)
    assert len(xh.sharding.device_set) == n_devices


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
