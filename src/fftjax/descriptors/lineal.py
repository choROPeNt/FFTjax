"""Line descriptors along a grid axis: lineal path and chord lengths (periodic lines)."""

import numpy as np

from fftjax.descriptors._grid import grid as _grid


def _runs(phase, n, i: int, axis: int) -> tuple[np.ndarray, int, int]:
    """Lengths (voxels) of the periodic phase-i runs along ``axis``; plus full lines and line length."""
    g = np.moveaxis(_grid(phase, n) == i, axis, -1)
    m = g.shape[-1]
    lines = g.reshape(-1, m)
    full = lines.all(axis=1)
    lines = lines[~full & lines.any(axis=1)]
    lines = np.take_along_axis(lines, (np.argmin(lines, axis=1)[:, None] + np.arange(m)) % m, axis=1)
    padded = np.pad(lines, ((0, 0), (1, 1))).astype(np.int8).ravel()  # each line now starts outside phase i
    edges = np.diff(padded)
    lengths = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    return lengths, int(full.sum()), m


def chord_lengths(phase, n, L, i: int = 1, axis: int = 0) -> np.ndarray:
    """Phase-i chord lengths along ``axis`` in units of L (lines entirely in phase i excluded)."""
    lengths, _, _ = _runs(phase, n, i, axis)
    return lengths * (L[axis] / n[axis])


def lineal_path(phase, n, i: int = 1, axis: int = 0) -> np.ndarray:
    """L(k), k = 1 .. n[axis] voxels: a segment of k voxels along ``axis`` lies in phase i; L(1) = phi_i."""
    lengths, full, m = _runs(phase, n, i, axis)
    k = np.arange(1, m + 1)
    starts = np.clip(lengths[None, :] - k[:, None] + 1, 0, None).sum(axis=1) + full * m
    return starts / np.prod(n)
