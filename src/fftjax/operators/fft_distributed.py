"""
Slab-decomposed distributed 3-D FFT for splitting one RVE across devices.

Real space is split along x into ``n_devices`` slabs (``n[0]`` and ``n[1]``
divisible by ``n_devices``):

1. local FFT along y, z
2. ``all_to_all``: x local, y split
3. local FFT along x
4. ``all_to_all`` back to the x-split layout

``pfft3d``/``pifft3d`` run under ``jax.shard_map`` (solvers.slabs) with the
same ``axis_name``; complex in, complex out like ``jnp.fft.fftn``/``ifftn``.
"""

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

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


def pfft3d(x_local: jnp.ndarray, axis_name: str) -> jnp.ndarray:
    """Forward 3-D FFT of one ``(..., nx_local, ny, nz)`` slab."""
    xh = jnp.fft.fft(x_local, axis=-2)
    xh = jnp.fft.fft(xh, axis=-1)
    xh = _transpose_x_to_y(xh, axis_name)
    xh = jnp.fft.fft(xh, axis=-3)
    xh = _transpose_y_to_x(xh, axis_name)
    return xh


def pifft3d(xhat_local: jnp.ndarray, axis_name: str) -> jnp.ndarray:
    """Inverse of ``pfft3d``; complex result."""
    x = jnp.fft.ifft(xhat_local, axis=-2)
    x = jnp.fft.ifft(x, axis=-1)
    x = _transpose_x_to_y(x, axis_name)
    x = jnp.fft.ifft(x, axis=-3)
    x = _transpose_y_to_x(x, axis_name)
    return x


def pfft3d_flat(x_local_flat: jnp.ndarray, n_local: tuple[int, ...], axis_name: str) -> jnp.ndarray:
    """``pfft3d`` on a flat ``(*lead, Nv_local)`` slab with local grid shape ``n_local``."""
    s = x_local_flat.shape
    xg = x_local_flat.reshape(s[:-1] + n_local)
    xh = pfft3d(xg, axis_name)
    return xh.reshape(s)


def pifft3d_flat(xhat_local_flat: jnp.ndarray, n_local: tuple[int, ...], axis_name: str) -> jnp.ndarray:
    """Inverse of ``pfft3d_flat``; real result."""
    s = xhat_local_flat.shape
    xg = xhat_local_flat.reshape(s[:-1] + n_local)
    x = pifft3d(xg, axis_name)
    return x.real.reshape(s)
