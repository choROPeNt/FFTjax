"""
Domain J-integral on a 2D voxel slice (small strain):

    J_m = int_A (sigma_ij du_i/dx_m - psi delta_mj) dq/dx_j dA,   psi = sigma : eps / 2

per unit thickness, with q = 1 around the crack tip and 0 outside the domain
(Shih et al. 1986; Li et al. 1985). psi = sigma : eps / 2 is the stored energy
of a 1-homogeneous stress (linear elastic, AT2 with the Amor or spectral
split). Path independence needs a homogeneous elastic region under the ramp
of q and no body forces. Fields in XYZ order, as utils.io.reader.read_xdmf
returns them.
"""

from typing import cast

import numpy as np

from fftjax.post.fields import from_voigt


def box_weight(n: tuple[int, int], h: float, x_range: tuple[float, float],
               y_range: tuple[float, float], ramp: float) -> np.ndarray:
    """(nx, ny) q: 1 on the box x_range x y_range (voxel centers), linear to 0 over ``ramp``."""
    def axis(m, lo, hi):
        c = (np.arange(m) + 0.5) * h
        return np.clip(np.minimum((c - (lo - ramp)) / ramp, ((hi + ramp) - c) / ramp), 0.0, 1.0)
    return axis(n[0], *x_range)[:, None] * axis(n[1], *y_range)[None, :]


def j_integral(stress: np.ndarray, strain: np.ndarray, displacement: np.ndarray,
               h: float, q: np.ndarray) -> np.ndarray:
    """
    (J_x, J_y) in stress x length (MPa mm = N/mm).

    stress, strain : (nx, ny, 6) Voigt (11, 22, 33, 12, 13, 23), tensor shear
    displacement   : (nx, ny, 3) total displacement (mean strain included)
    h              : voxel edge
    q              : (nx, ny) weight, see ``box_weight``
    """
    sig = from_voigt(stress)[..., :2, :2]
    eps = from_voigt(strain)
    psi = 0.5 * np.einsum("...ij,...ij->...", from_voigt(stress), eps)
    du = np.stack(cast(list[np.ndarray], np.gradient(displacement[..., :2], h, axis=(0, 1))), axis=-1)   # du_i/dx_m: (..., i, m)
    dq = np.stack(cast(list[np.ndarray], np.gradient(q, h)), axis=-1)                                     # dq/dx_j
    J = [np.sum(np.einsum("...ij,...i,...j->...", sig, du[..., m], dq) - psi * dq[..., m]) * h * h
         for m in range(2)]
    return np.asarray(J)


def crack_tip(damage: np.ndarray, row: int, threshold: float = 0.9) -> int:
    """Number of leading voxels along ``row`` (x) with damage >= threshold: the tip index."""
    cracked = damage[:, row] >= threshold
    return int(np.argmin(cracked)) if not cracked.all() else cracked.size
