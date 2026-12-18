"""Instance-label grids of segmented fibers: block coarsening and a minimum matrix gap."""

from typing import cast

import numpy as np
from scipy.ndimage import distance_transform_edt, find_objects


def coarsen_labels(labels: np.ndarray, f: int) -> np.ndarray:
    """
    Block coarsening of a 2-D instance-label grid (0 matrix) by f: a block is fiber
    by majority of its fiber pixels (as ``mask.mean() >= 0.5``), labeled by its most
    frequent instance. Trailing rows/columns that do not fill a block are cut.
    """
    if f <= 1:
        return labels.copy()
    h, w = (s // f * f for s in labels.shape)
    m, n = h // f, w // f
    blk = labels[:h, :w].reshape(m, f, n, f).transpose(0, 2, 1, 3).reshape(m * n, f * f)
    fiber = (blk > 0).mean(axis=1) >= 0.5
    out = np.zeros(m * n, dtype=labels.dtype)
    row, col = np.nonzero((blk > 0) & fiber[:, None])
    keys, counts = np.unique(np.stack([row, blk[row, col]]), axis=1, return_counts=True)
    first = np.lexsort((-counts, keys[0]))                        # per block, most frequent first
    best = first[np.r_[True, keys[0, first[1:]] != keys[0, first[:-1]]]]
    out[keys[0, best]] = keys[1, best]
    return out.reshape(m, n)


def relabel(labels: np.ndarray) -> np.ndarray:
    """Consecutive instance ids 1..k (0 kept) as uint16."""
    ids, inv = np.unique(labels, return_inverse=True)
    if ids.size > np.iinfo(np.uint16).max:
        raise ValueError(f"{ids.size - 1} instances do not fit uint16")
    out = inv.reshape(labels.shape).astype(np.uint16)
    return out if ids[0] == 0 else out + 1


def _nearest_other(work: np.ndarray, core: tuple[slice, slice], reach: int
                   ) -> tuple[np.ndarray, np.ndarray]:
    """
    Per voxel of the core region of the padded grid ``work``: the distance to the
    nearest voxel of a different instance (inf beyond ``reach``) and that instance.
    """
    shape = tuple(s.stop - s.start for s in core)
    dist = np.full(shape, np.inf)
    other = np.zeros(shape, dtype=work.dtype)
    c = work[core]
    for i, box in enumerate(find_objects(c), start=1):
        if box is None:
            continue
        # The box in padded coordinates, grown by ``reach`` (padding >= reach keeps it inside).
        lo = [b.start + s.start - reach for b, s in zip(box, core)]
        hi = [b.stop + s.start + reach for b, s in zip(box, core)]
        crop = work[lo[0]:hi[0], lo[1]:hi[1]]
        others = (crop > 0) & (crop != i)
        if not others.any():
            continue
        d, idx = cast(tuple[np.ndarray, np.ndarray],
                      distance_transform_edt(~others, return_indices=True))
        mine = c[box] == i
        sl = (slice(reach, reach + mine.shape[0]), slice(reach, reach + mine.shape[1]))
        dd = np.asarray(d)[sl]
        nearest = crop[idx[0][sl], idx[1][sl]]
        tgt = (box[0], box[1])
        dist[tgt] = np.where(mine, dd, dist[tgt])
        other[tgt] = np.where(mine, nearest, other[tgt])
    return dist, other


def separate_instances(labels: np.ndarray, gap: int, periodic: bool = True) -> np.ndarray:
    """
    Remove fiber voxels until any two different instances of a 2-D label grid
    (0 matrix) are at least ``gap`` matrix voxels apart, i.e. voxel centers at
    distance >= gap + 1 (so no 8-neighbor contact for gap >= 1). Both sides of
    a contact give up the voxels within half that distance; what still conflicts
    is taken from the larger instance. Periodic across the grid edges if
    ``periodic``.
    """
    if gap <= 0:
        return labels.copy()
    if labels.ndim != 2:
        raise ValueError(f"2-D label grid expected, got shape {labels.shape}")
    D = gap + 1.0
    reach = gap + 2
    lab = relabel(labels).astype(np.int32)
    core = (slice(reach, reach + lab.shape[0]), slice(reach, reach + lab.shape[1]))
    mode = "wrap" if periodic else "constant"
    area = np.bincount(lab.ravel())
    rank = np.zeros_like(area)
    rank[np.lexsort((np.arange(area.size), area))] = np.arange(area.size)   # by (area, id)

    dist, _ = _nearest_other(np.pad(lab, reach, mode=mode), core, reach)
    lab[dist < D / 2] = 0
    while True:
        dist, other = _nearest_other(np.pad(lab, reach, mode=mode), core, reach)
        clash = dist < D
        if not clash.any():
            return lab
        # The larger of each clashing pair gives way; along a chain of growing
        # instances the largest always does, so every pass removes something.
        lab[clash & (rank[lab] > rank[other])] = 0


def min_instance_distance(labels: np.ndarray, periodic: bool = True, reach: int = 8) -> float:
    """Smallest center distance between voxels of different instances, inf beyond ``reach``."""
    lab = relabel(labels).astype(np.int32)
    core = (slice(reach, reach + lab.shape[0]), slice(reach, reach + lab.shape[1]))
    dist, _ = _nearest_other(np.pad(lab, reach, mode="wrap" if periodic else "constant"), core, reach)
    return float(dist.min())
