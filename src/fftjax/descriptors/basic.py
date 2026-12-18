"""Scalar descriptors: phase fractions and interface density."""

import numpy as np

from fftjax.descriptors._grid import grid as _grid


def volume_fractions(phase) -> dict[int, float]:
    """``{phase id: volume fraction}``."""
    ids, counts = np.unique(np.asarray(phase), return_counts=True)
    return {int(i): float(c) / np.asarray(phase).size for i, c in zip(ids, counts)}


def interface_density(phase, n, L) -> float:
    """
    Interface area per volume from the voxel faces between different phases.
    Staircase measure: it overestimates a smooth interface (circle 4/pi, sphere 3/2).
    """
    g = _grid(phase, n)
    dx = [Li / ni for Li, ni in zip(L, n)]
    volume = float(np.prod(L))
    area = 0.0
    for axis in range(g.ndim):
        if g.shape[axis] < 2:
            continue
        faces = np.count_nonzero(g != np.roll(g, 1, axis=axis))
        area += faces * np.prod([dx[a] for a in range(g.ndim) if a != axis])
    return area / volume
