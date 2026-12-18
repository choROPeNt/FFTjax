"""
Compact-tension-like periodic cell for J-integral fracture toughness
(Schneider, Felber & Kaestner 2026, Eng. Fract. Mech. 112580, Fig. 1).

Thin "air" layers cut the periodic cell along its right edge and along the
top and bottom except for the first ``strip`` in x, which stays continuous
across the periodic y boundary: the two load-bearing arms of a CT specimen. A prescribed
mean eps_yy then opens the initial crack (mid-height, from the left edge, H
prescribed) in mode I. An outer frame carries no crack driving force, so the
arms do not fracture.
"""

from typing import NamedTuple

import numpy as np

SPECIMEN, FRAME, AIR = 0, 1, 2


class CTCell(NamedTuple):
    """
    phase : (nx, ny) int, SPECIMEN / FRAME / AIR, or microstructure phases
            offset by 3 (``phase - 3``) where one is embedded
    crack : (nx, ny) bool, initial crack voxels (prescribe H there)
    L     : (Lx, Ly) cell size
    tip   : (x, y) initial crack tip
    """

    phase: np.ndarray
    crack: np.ndarray
    L:     tuple[float, float]
    tip:   tuple[float, float]


def make_ct_cell(
    n:          int,
    w:          float,
    a0:         float,
    air_right:  float,
    air_edge:   float,
    strip:      float,
    frame:      float,
    microstructure: np.ndarray | None = None,
    window:     tuple[float, float, float, float] | None = None,
) -> CTCell:
    """
    CT-like cell on an n x n grid of edge w (lengths in the unit of w).

    Parameters
    ----------
    a0         : initial crack length from the left edge, at y = w / 2
    air_right  : width of the air layer along x = w
    air_edge   : thickness of the air layers along y = 0 and y = w, from x = strip on
    strip      : length of the load-bearing arms (no top/bottom air there)
    frame      : width of the zero-driving-force band along the specimen edges
    microstructure : optional (mx, my) int phases, embedded at ``window``
    window     : (x0, y0, x1, y1) of the embedded microstructure; the rest of
                 the specimen is the homogeneous padding for the J path
    """
    h = w / n
    x = (np.arange(n) + 0.5) * h
    X, Y = np.meshgrid(x, x, indexing="ij")
    phase = np.full((n, n), SPECIMEN, dtype=np.int32)

    air = (X >= w - air_right) | (((Y < air_edge) | (Y >= w - air_edge)) & (X >= strip))
    specimen = ~air
    # Frame: specimen voxels within `frame` of the cell edge or the air.
    near_edge = (X < frame) | (Y < air_edge + frame) | (Y >= w - air_edge - frame) | (X >= w - air_right - frame)
    phase[specimen & near_edge] = FRAME
    phase[air] = AIR

    j_c = n // 2                                # one voxel row at mid-height
    yc = x[j_c]
    crack = np.zeros((n, n), dtype=bool)
    crack[:, j_c] = x < a0
    if not crack.any():
        raise ValueError("initial crack misses the grid: a0 or n too small")
    phase[crack] = SPECIMEN                     # the crack must be able to damage

    if microstructure is not None:
        if window is None:
            raise ValueError("an embedded microstructure needs its window")
        x0, y0, x1, y1 = window
        inside = (X >= x0) & (X < x1) & (Y >= y0) & (Y < y1)
        ix, iy = np.nonzero(inside)
        mx, my = microstructure.shape
        i = np.clip(((x[ix] - x0) / (x1 - x0) * mx).astype(int), 0, mx - 1)
        j = np.clip(((x[iy] - y0) / (y1 - y0) * my).astype(int), 0, my - 1)
        phase[ix, iy] = 3 + microstructure[i, j]

    return CTCell(phase, crack, (w, w), (a0, yc))
