"""
Real FFTs of flat per-voxel fields on one device, and the half-spectrum layout
every Fourier-space array of the solvers uses.

The fields are real, so only half of the spectrum is kept: along ``half_axis``
the bins ``0 .. n // 2``. Flat index 0 is the DC bin, as in the full spectrum.
The slab-decomposed transforms (``fft_distributed``) use the same layout.
"""

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

import jax.numpy as jnp


def half_axis(n: tuple[int, ...]) -> int:
    """Axis kept as half spectrum: the last one with more than one voxel."""
    return max((i for i, ni in enumerate(n) if ni > 1), default=len(n) - 1)


def spectral_shape(n: tuple[int, ...]) -> tuple[int, ...]:
    """Grid shape of the half spectrum of a real field on ``n``."""
    a = half_axis(n)
    return tuple(n[:a]) + (n[a] // 2 + 1,) + tuple(n[a + 1:])


def _axes(n: tuple[int, ...]) -> tuple[int, ...]:
    """Transform axes, the half axis last (``rfftn`` halves the last one listed)."""
    a, nd = half_axis(n), len(n)
    return tuple(i - nd for i in range(nd) if i != a) + (a - nd,)


def rfftn_flat(v: jnp.ndarray, n: tuple[int, ...]) -> jnp.ndarray:
    """Real ``(*lead, Nv)`` on grid ``n`` -> complex ``(*lead, Nh)`` half spectrum."""
    lead = v.shape[:-1]
    return jnp.fft.rfftn(v.reshape(lead + tuple(n)), axes=_axes(n)).reshape(lead + (-1,))


def irfftn_flat(vh: jnp.ndarray, n: tuple[int, ...]) -> jnp.ndarray:
    """Inverse of ``rfftn_flat``; real ``(*lead, Nv)``."""
    lead, axes = vh.shape[:-1], _axes(n)
    out = jnp.fft.irfftn(vh.reshape(lead + spectral_shape(n)), s=tuple(n[a] for a in axes), axes=axes)
    return out.reshape(lead + (-1,))
