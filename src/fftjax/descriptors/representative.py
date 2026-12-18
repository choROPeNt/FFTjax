"""
Representative volume size from the integral range (Matheron 1971; Kanit et al. 2003).

For a statistically homogeneous, ergodic medium, the variance of a property Z averaged over a
window V decays as ``D2_Z(V) = D2_Z * (A / V)**alpha`` for V >> A, with the point variance D2_Z
(phi (1 - phi) for the phase indicator) and the integral range A (alpha = 1 for phi). Volumes
and lengths are in the units of L (or voxels with L = n).
"""

import numpy as np

from fftjax.descriptors._grid import grid as _grid


def integral_range_covariance(S2, phi: float, L) -> tuple[np.ndarray, np.ndarray]:
    """
    ``(R, A(R))``: A = int (S2(r) - phi^2) dr / (phi (1 - phi)) summed over the offsets
    |r| <= R. Read A off the plateau at a few correlation lengths: the tail only adds noise,
    and over all offsets of a periodic S2 the integral is exactly 0.
    """
    shape = S2.shape
    axes = [np.fft.fftfreq(m, d=1.0 / m) * (Li / m) for m, Li in zip(shape, L)]
    r = np.sqrt(sum(x ** 2 for x in np.meshgrid(*axes, indexing="ij"))).ravel()
    dV = np.prod([Li / m for m, Li in zip(shape, L) if m > 1])
    order = np.argsort(r, kind="stable")
    r, c = r[order], (S2.ravel()[order] - phi ** 2) * dV / (phi * (1.0 - phi))
    last = np.r_[r[1:] != r[:-1], True]                 # one value per distinct |r|
    keep = r <= 0.5 * min(Li for Li, m in zip(L, shape) if m > 1)
    return r[last & keep], np.cumsum(c)[last & keep]


def window_fractions(phase, n, L, size: float, i: int = 1) -> tuple[np.ndarray, float]:
    """``(phi_i per window, V)`` over non-overlapping cubic windows of side ``size`` (length units)."""
    g = (_grid(phase, n) == i).astype(float)
    dx = np.array([Li / ni for Li, ni in zip(L, g.shape)])
    active = [a for a in range(g.ndim) if g.shape[a] > 1]
    w = [max(1, int(round(size / dx[a]))) if a in active else g.shape[a] for a in range(g.ndim)]
    m = [g.shape[a] // w[a] for a in range(g.ndim)]
    if min(m) < 1:
        return np.empty(0), float("nan")
    crop = g[tuple(slice(0, m[a] * w[a]) for a in range(g.ndim))]
    blocks = crop.reshape([v for a in range(g.ndim) for v in (m[a], w[a])])
    phis = blocks.mean(axis=tuple(range(1, 2 * g.ndim, 2))).ravel()
    return phis, float(np.prod([w[a] * dx[a] for a in active]))


def window_variance(phase, n, L, sizes, i: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    ``(V, D2, count)``: variance of phi_i over the windows of each side in sizes, about the
    image mean (ddof=1: that mean comes from the same windows).
    """
    V, D2, count = [], [], []
    for size in sizes:
        phis, v = window_fractions(phase, n, L, size, i)
        if phis.size < 2:
            continue
        V.append(v)
        D2.append(np.var(phis, ddof=1))
        count.append(phis.size)
    return np.array(V), np.array(D2), np.array(count)


def fit_integral_range(V, D2, D2_point: float, alpha: float | None = 1.0) -> tuple[float, float]:
    """
    ``(A, alpha)`` from window variances, D2(V) = D2_point (A / V)**alpha, least squares in log
    space; alpha=None also fits the exponent. Use only windows well above A.
    """
    x, y = np.log(np.asarray(V)), np.log(np.asarray(D2) / D2_point)
    if alpha is None:
        slope, icpt = np.polyfit(x, y, 1)
        alpha = float(-slope)
        return float(np.exp(icpt / alpha)), float(alpha)
    return float(np.exp(np.mean(y + alpha * x) / alpha)), float(alpha)


def rve_volume(A: float, D2_point: float, mean: float, eps: float, n: int = 1,
               alpha: float = 1.0) -> float:
    """
    Smallest V whose mean over n realizations has relative error eps (2 sigma, ~95 %):
    eps = 2 D_Z(V) / (mean sqrt(n)). n = 1: one RVE; n > 1: n smaller volumes (SVEs).
    """
    return float(A * (4.0 * D2_point / (eps ** 2 * mean ** 2 * n)) ** (1.0 / alpha))


def n_realizations(V: float, A: float, D2_point: float, mean: float, eps: float,
                   alpha: float = 1.0) -> int:
    """Realizations of size V (SVEs) needed for relative error eps of the mean."""
    return int(np.ceil(4.0 * D2_point * (A / V) ** alpha / (eps ** 2 * mean ** 2)))
