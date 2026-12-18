"""
Correlation functions over voxel offsets r (shape n; r = 0 at index 0,
negative offsets wrapped, ``np.fft.fftfreq`` order), each by FFT.
"""

from typing import cast

import jax.numpy as jnp
import numpy as np
from scipy import ndimage

from fftjax.descriptors._grid import grid as _grid


def _autocorrelation(a, b=None) -> np.ndarray:
    """<a(x) b(x + r)> over the periodic grid, for all r (one rfftn pair)."""
    fa = jnp.fft.rfftn(jnp.asarray(a, float))
    fb = fa if b is None else jnp.fft.rfftn(jnp.asarray(b, float))
    corr = jnp.fft.irfftn(jnp.conj(fa) * fb, s=a.shape) / a.size
    return np.asarray(corr)


def _correlation_open(a, b=None) -> np.ndarray:
    """
    Non-periodic <a(x) b(x + r)> over the pairs inside the image, zero-padded FFT divided by
    the overlap count; offsets as in the periodic case (shape of a, fftfreq order).
    """
    shape = a.shape
    pad = tuple(2 * m for m in shape)
    ones = np.ones(shape)

    def corr(u, v):
        fu = jnp.fft.rfftn(jnp.asarray(u, float), s=pad)
        fv = fu if v is None else jnp.fft.rfftn(jnp.asarray(v, float), s=pad)
        return jnp.fft.irfftn(jnp.conj(fu) * fv, s=pad)

    idx = np.ix_(*[np.fft.fftfreq(m, d=1.0 / m).astype(int) % (2 * m) for m in shape])
    total = np.asarray(corr(a, b))[idx]
    count = np.asarray(corr(ones, None))[idx]
    return total / np.maximum(np.rint(count), 1.0)


def two_point_correlation(phase, n, i: int = 1, j: int | None = None,
                          periodic: bool = True) -> np.ndarray:
    """
    S2_ij(r) on the grid of offsets (shape n); S2_ii(0) = phi_i, periodic mean over r = phi_i phi_j.
    ``periodic=False`` for images (micrographs): only pairs inside the image count.
    """
    g = _grid(phase, n)
    b = None if j is None or j == i else g == j
    return _autocorrelation(g == i, b) if periodic else _correlation_open(g == i, b)


def cluster_labels(mask: np.ndarray, periodic: bool = True) -> tuple[np.ndarray, int]:
    """Face-connected clusters of a boolean grid, joined across the periodic faces: (labels, count)."""
    labels, count = cast(tuple[np.ndarray, int], ndimage.label(mask))
    if not periodic:
        return labels, int(count)
    parent = np.arange(count + 1)

    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for axis in range(mask.ndim):
        if mask.shape[axis] < 2:
            continue
        a = np.take(labels, 0, axis=axis).ravel()
        b = np.take(labels, -1, axis=axis).ravel()
        for p, q in zip(a[(a > 0) & (b > 0)], b[(a > 0) & (b > 0)]):
            rp, rq = root(p), root(q)
            if rp != rq:
                parent[max(rp, rq)] = min(rp, rq)
    roots = np.array([root(k) for k in range(count + 1)])
    _, compact = np.unique(roots, return_inverse=True)       # root 0 (background) stays 0
    return compact[labels], int(compact.max())


def two_point_cluster_function(phase, n, i: int = 1, batch: int = 64,
                               periodic: bool = True) -> np.ndarray:
    """
    C2(r) <= S2(r): x and x + r in the same cluster of phase i; one FFT per cluster.
    ``periodic=False`` for images: clusters end at the edges, only pairs inside count.
    """
    g = _grid(phase, n)
    labels, count = cluster_labels(g == i, periodic)
    shape = g.shape if periodic else tuple(2 * m for m in g.shape)
    axes = tuple(range(1, g.ndim + 1))
    flat = jnp.asarray(labels.ravel())
    total = jnp.zeros(shape[:-1] + (shape[-1] // 2 + 1,))
    for start in range(1, count + 1, batch):
        ks = jnp.arange(start, min(start + batch, count + 1))
        masks = (flat[None, :] == ks[:, None]).astype(float).reshape((-1,) + g.shape)
        f = jnp.fft.rfftn(masks, s=shape, axes=axes)
        total = total + jnp.sum(jnp.abs(f) ** 2, axis=0)
    corr = np.asarray(jnp.fft.irfftn(total, s=shape))
    if periodic:
        return corr / g.size
    idx = np.ix_(*[np.fft.fftfreq(m, d=1.0 / m).astype(int) % (2 * m) for m in g.shape])
    count_r = np.asarray(jnp.fft.irfftn(jnp.abs(jnp.fft.rfftn(jnp.ones(g.shape), s=shape)) ** 2, s=shape))
    return corr[idx] / np.maximum(np.rint(count_r[idx]), 1.0)


def three_point_correlation(phase, n, r1, i: int = 1) -> np.ndarray:
    """S3(r1, r2) for one offset r1 (voxels, per axis) over all r2; S3(0, r2) = S2(r2)."""
    g = (_grid(phase, n) == i).astype(float)
    pair = g * np.roll(g, [-int(v) for v in r1], axis=tuple(range(g.ndim)))   # I(x) I(x + r1)
    return _autocorrelation(pair, g)


def radial_average(field: np.ndarray, L, n_bins: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """``(r, f(r))``: a map over offsets averaged in shells of |r| (minimum image), r up to L/2."""
    shape = field.shape
    axes = [np.fft.fftfreq(ni, d=1.0 / ni) * (Li / ni) for ni, Li in zip(shape, L)]
    r = np.sqrt(sum(a ** 2 for a in np.meshgrid(*axes, indexing="ij")))
    r_max = 0.5 * min(Li for Li, ni in zip(L, shape) if ni > 1)
    dr = min(Li / ni for Li, ni in zip(L, shape) if ni > 1)
    n_bins = n_bins or int(r_max / dr)
    edges = np.linspace(0.0, r_max, n_bins + 1)
    idx = np.digitize(r.ravel(), edges) - 1
    keep = (idx >= 0) & (idx < n_bins)
    sums = np.bincount(idx[keep], weights=field.ravel()[keep], minlength=n_bins)
    counts = np.bincount(idx[keep], minlength=n_bins)
    centers = 0.5 * (edges[1:] + edges[:-1])
    centers[0] = 0.0
    sums[0], counts[0] = field.flat[0], 1                     # the first shell is r = 0 itself
    ok = counts > 0
    return centers[ok], sums[ok] / counts[ok]
