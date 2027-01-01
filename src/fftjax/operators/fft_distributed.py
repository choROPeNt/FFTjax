"""
Slab-decomposed distributed 3-D FFT for splitting one RVE across devices.

Real space is split along x into ``n_devices`` slabs (``n[0]`` and ``n[1]``
divisible by ``n_devices``):

1. local FFT along y, z (real-to-complex along z, or along y for ``nz = 1``)
2. ``all_to_all``: x local, y split
3. local FFT along x

The spectrum stays in y-slabs; the inverse runs the steps backwards, so a
transform pair costs two exchanges. Fourier-space arrays (frequencies, Green
operator) are brought into that layout once, by ``spectral_slabs``.

``pfft3d``/``pifft3d`` run under ``jax.shard_map`` (solvers.slabs) with the
same ``axis_name``; real in, half spectrum out.
"""

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from fftjax.operators.fft import spectral_shape
from fftjax.utils.devices import device_cap

AXIS = "i"


def x_slab_mesh(n_devices: int) -> Mesh:
    """1-D mesh over the first ``n_devices`` local devices, axis ``AXIS``."""
    return Mesh(np.array(jax.local_devices()[:n_devices]), (AXIS,))


def x_slab_spec(ndim: int) -> P:
    """PartitionSpec splitting the last (voxel) axis into contiguous x-slabs."""
    return P(*([None] * (ndim - 1)), AXIS)


def x_slab_shard_map(f: Callable, n_devices: int, in_specs: Any, out_specs: Any) -> Callable[..., Any]:
    """
    ``jax.shard_map`` of ``f`` over ``x_slab_mesh(n_devices)``.

    Typed here because jax.shard_map has no return annotation and checkers
    infer its one-argument decorator form.
    """
    return jax.shard_map(f, mesh=x_slab_mesh(n_devices), in_specs=in_specs, out_specs=out_specs)


def shard_x_slabs(field: jnp.ndarray, n_devices: int) -> jnp.ndarray:
    """
    Place ``(*lead, Nv)`` as x-slabs across devices (no-op if already so).

    Keeps the global shape, so plain ``jnp`` code stays correct and
    ``shard_map`` consumes it without a copy.
    """
    return jax.device_put(field, NamedSharding(x_slab_mesh(n_devices), x_slab_spec(field.ndim)))


def choose_device_count(n: tuple[int, ...], n_devices: int | None = None) -> int:
    """
    Largest ``d <= cap`` with ``n[0] % d == n[1] % d == 0``; the cap is
    ``min(local devices, n_devices)``, or the process policy
    (``utils.devices.set_decomposition``) when ``n_devices`` is None.

    Never errors; 1 means the single-device path.
    """
    cap = device_cap(n) if n_devices is None else min(jax.local_device_count(), n_devices)
    for d in range(cap, 0, -1):
        if n[0] % d == 0 and n[1] % d == 0:
            return d
    return 1


def _transpose_x_to_y(x: jnp.ndarray, axis_name: str) -> jnp.ndarray:
    """(..., nx_local, ny, nz) -> (..., nx, ny_local, nz)."""
    split_axis, concat_axis = x.ndim - 2, x.ndim - 3
    return lax.all_to_all(x, axis_name, split_axis=split_axis, concat_axis=concat_axis, tiled=True)


def _transpose_y_to_x(x: jnp.ndarray, axis_name: str) -> jnp.ndarray:
    """(..., nx, ny_local, nz) -> (..., nx_local, ny, nz)."""
    split_axis, concat_axis = x.ndim - 3, x.ndim - 2
    return lax.all_to_all(x, axis_name, split_axis=split_axis, concat_axis=concat_axis, tiled=True)


def _pad_y(x: jnp.ndarray, pad: int) -> jnp.ndarray:
    return jnp.pad(x, [(0, 0)] * (x.ndim - 2) + [(0, pad), (0, 0)]) if pad else x


def spectral_slabs(a: jnp.ndarray, n: tuple[int, ...], n_devices: int) -> jnp.ndarray:
    """
    Half-spectrum array ``(*lead, Nh)`` in ``build_freq_grid`` order, reordered
    so that its x-slab sharding hands each device the y-slab ``pfft3d`` leaves
    it with: block d holds ``(kx, ky of device d, kz)``. Flat index 0 stays DC.

    For ``nz = 1`` the halved y axis is padded to a multiple of the device
    count by repeating the last bin (finite values; the data there is zero).
    """
    if n_devices == 1:
        return a
    lead, (mx, my, mz) = a.shape[:-1], spectral_shape(tuple(n))
    g = a.reshape(lead + (mx, my, mz))
    pad = -my % n_devices
    if pad:
        g = jnp.pad(g, [(0, 0)] * len(lead) + [(0, 0), (0, pad), (0, 0)], mode="edge")
    g = g.reshape(lead + (mx, n_devices, -1, mz))
    return jnp.moveaxis(g, -3, -4).reshape(lead + (-1,))


def pfft3d(x_local: jnp.ndarray, axis_name: str) -> jnp.ndarray:
    """
    Forward 3-D FFT of one real ``(..., nx_local, ny, nz)`` x-slab. The result
    stays a y-slab of the half spectrum, ``(..., nx, ny / d, nz // 2 + 1)``:
    no exchange back, Fourier-space arrays are laid out to match (``spectral_slabs``).

    For ``nz = 1`` the y axis is the halved one, zero-padded to a multiple of
    the device count d before it is split: ``(..., nx, ceil((ny // 2 + 1) / d), 1)``.
    """
    nz = x_local.shape[-1]
    if nz > 1:
        xh = jnp.fft.fft(jnp.fft.rfft(x_local, axis=-1), axis=-2)
    else:
        xh = jnp.fft.rfft(x_local, axis=-2)
        xh = _pad_y(xh, -xh.shape[-2] % lax.axis_size(axis_name))
    return jnp.fft.fft(_transpose_x_to_y(xh, axis_name), axis=-3)


def pifft3d(xhat_local: jnp.ndarray, n_local: tuple[int, ...], axis_name: str) -> jnp.ndarray:
    """Inverse of ``pfft3d``; real x-slab ``(..., *n_local)``. The real transform comes last."""
    ny, nz = n_local[-2:]
    x = _transpose_y_to_x(jnp.fft.ifft(xhat_local, axis=-3), axis_name)
    if nz > 1:
        return jnp.fft.irfft(jnp.fft.ifft(x, axis=-2), n=nz, axis=-1)
    return jnp.fft.irfft(x[..., : ny // 2 + 1, :], n=ny, axis=-2)


def pfft3d_flat(x_local_flat: jnp.ndarray, n_local: tuple[int, ...], axis_name: str) -> jnp.ndarray:
    """``pfft3d`` on a flat ``(*lead, Nv_local)`` slab with local grid shape ``n_local``; ``(*lead, Nh_local)``."""
    lead = x_local_flat.shape[:-1]
    return pfft3d(x_local_flat.reshape(lead + tuple(n_local)), axis_name).reshape(lead + (-1,))


def pifft3d_flat(xhat_local_flat: jnp.ndarray, n_local: tuple[int, ...], axis_name: str) -> jnp.ndarray:
    """Inverse of ``pfft3d_flat``; real ``(*lead, Nv_local)``."""
    lead = xhat_local_flat.shape[:-1]
    nx = n_local[0] * lax.axis_size(axis_name)
    xg = xhat_local_flat.reshape(lead + (nx, -1, spectral_shape(tuple(n_local))[-1]))
    return pifft3d(xg, tuple(n_local), axis_name).reshape(lead + (-1,))
