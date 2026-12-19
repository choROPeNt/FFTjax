"""SVE windows of segmented micrographs (fiber instance labels) as voxel grids."""

import numpy as np
from scipy.ndimage import distance_transform_edt

from fftjax.generation.instances import coarsen_labels, separate_instances

MATRIX, FIBER, INTERPHASE = 0, 1, 2


def gap_voxels(gcfg: dict, dx: float) -> int:
    """Minimum matrix voxels between fibers from ``fiber_gap_um`` (rounded up), dx in mm."""
    return int(np.ceil(float(gcfg.get("fiber_gap_um", 0.0)) * 1e-3 / dx - 1e-9))


def sve_geometry(labels: np.ndarray, gcfg: dict) -> tuple[np.ndarray, tuple, tuple]:
    """
    (phase (nx, ny) int, n, L [mm]) of one SVE window of fiber instance labels.

    ``gcfg`` keys: window_um (edge), coarsen (block factor), boundary (periodic |
    mirrored: doubles the grid), fiber_gap_um (fibers pulled apart to at least this
    much matrix, rounded up to voxels), fiber_gap_boundary (periodic | mirrored: what a
    fiber sees across the window edge while the gap is made; mirrored leaves the cut
    fibers at the edge untouched, also on a periodic cell; default: boundary), refine (each voxel split in refine^2 after
    the fibers are pulled apart: the same geometry on a finer grid; default 1),
    interphase_um (shell around each fiber, at least one voxel; 0 = none).
    One voxel along the fibers (z).
    """
    f = int(gcfg.get("coarsen", 1))
    w = labels.shape[0]
    if w % f:
        raise ValueError(f"coarsen {f} does not divide the window of {w} px")
    dx = float(gcfg["window_um"]) * 1e-3 / (w // f)          # mm
    boundary = gcfg.get("boundary", "periodic")
    if boundary not in ("periodic", "mirrored"):
        raise ValueError(f"boundary must be periodic or mirrored, got {boundary!r}")
    # Mirrored: the copies only meet themselves at the mirror planes, so the window's
    # own (non-periodic) gaps carry over.
    gap_boundary = gcfg.get("fiber_gap_boundary", boundary)
    if gap_boundary not in ("periodic", "mirrored"):
        raise ValueError(f"fiber_gap_boundary must be periodic or mirrored, got {gap_boundary!r}")
    labels = separate_instances(coarsen_labels(labels, f), gap_voxels(gcfg, dx),
                                periodic=gap_boundary == "periodic")
    r = int(gcfg.get("refine", 1))
    if r < 1:
        raise ValueError(f"refine must be >= 1, got {r}")
    fiber = np.repeat(np.repeat(labels > 0, r, axis=0), r, axis=1)
    dx /= r
    if boundary == "mirrored":
        fiber = np.block([[fiber, fiber[:, ::-1]], [fiber[::-1, :], fiber[::-1, ::-1]]])
    phase = np.where(fiber, FIBER, MATRIX)
    t = float(gcfg.get("interphase_um", 0.0)) * 1e-3
    if t > 0:
        # Periodic distance: the tiled cell's center tile.
        dist = distance_transform_edt(~np.tile(fiber, (3, 3)))
        dist = np.asarray(dist)[fiber.shape[0]:2 * fiber.shape[0], fiber.shape[1]:2 * fiber.shape[1]]
        phase[(~fiber) & (dist * dx <= max(t, dx))] = INTERPHASE
    n = (*phase.shape, 1)
    return phase, n, (n[0] * dx, n[1] * dx, dx)


def select_indices(cfg_select, n_total: int) -> list[int]:
    """SVE indices from a config's ``select``: all | [i, ...] | a text file of indices."""
    if cfg_select in (None, "all"):
        return list(range(n_total))
    if isinstance(cfg_select, str):
        return [int(v) for v in np.loadtxt(cfg_select, dtype=int, ndmin=1)]
    return [int(v) for v in cfg_select]
