"""
Strain-energy splits psi = psi_pos + psi_neg for phase-field fracture, one
voxel each, shared by the field-level and autodiff paths; ``get_split`` picks
one by name.
"""

from functools import partial
from typing import Callable

import jax
import jax.numpy as jnp

SplitFn = Callable[[jnp.ndarray, float | jnp.ndarray, float | jnp.ndarray],
                   tuple[jnp.ndarray, jnp.ndarray]]


def amor_split(
    eps: jnp.ndarray,
    lam: float | jnp.ndarray,
    mu: float | jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """
    Volumetric-deviatoric split of one voxel (Amor et al. 2009):

        K       = lam + 2 mu / 3
        psi_pos = K/2 <tr eps>_+^2 + mu eps_dev : eps_dev
        psi_neg = K/2 <tr eps>_-^2

    ``eps`` is symmetrized first: autodiff would otherwise treat eps_ij and
    eps_ji as independent.

    Returns
    -------
    psi_pos, psi_neg : scalars
    """
    eps = 0.5 * (eps + eps.T)
    K = lam + 2.0 * mu / 3.0
    tr_eps = jnp.trace(eps)
    eps_dev = eps - (tr_eps / 3.0) * jnp.eye(3)
    psi_pos = 0.5 * K * _ramp_sq(tr_eps, 1.0) + mu * jnp.sum(eps_dev ** 2)
    psi_neg = 0.5 * K * _ramp_sq(tr_eps, -1.0)
    return psi_pos, psi_neg


def miehe_split(
    eps: jnp.ndarray,
    lam: float | jnp.ndarray,
    mu: float | jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """
    Spectral split of one voxel (Miehe, Welschinger & Hofacker 2010), eps_i
    the principal strains:

        psi_pos = lam/2 <tr eps>_+^2 + mu sum_i <eps_i>_+^2
        psi_neg = lam/2 <tr eps>_-^2 + mu sum_i <eps_i>_-^2

    Twice differentiable by autodiff at repeated principal strains (see
    ``_spectral_energy``). ``eps`` is symmetrized first.

    Returns
    -------
    psi_pos, psi_neg : scalars
    """
    eps = 0.5 * (eps + eps.T)
    tr_eps = jnp.trace(eps)
    psi_pos = 0.5 * lam * _ramp_sq(tr_eps, 1.0) + mu * _spectral_energy(eps, 1.0)
    psi_neg = 0.5 * lam * _ramp_sq(tr_eps, -1.0) + mu * _spectral_energy(eps, -1.0)
    return psi_pos, psi_neg


_SPLITS: dict[str, SplitFn] = {"amor": amor_split, "miehe": miehe_split}


def get_split(name: str) -> SplitFn:
    """Split by name: ``"amor"`` or ``"miehe"``."""
    try:
        return _SPLITS[name]
    except KeyError:
        raise ValueError(f"unknown split {name!r}, expected one of {sorted(_SPLITS)}") from None


# ── spectral functions of a symmetric 3x3 strain ─────────────────────────────
#
# Autodiff through eigh is NaN at repeated eigenvalues (1/(w_i - w_j) in its
# derivative), which every uniaxial or zero strain has. Both levels below get
# their derivative in closed form instead, which only needs the eigenvalues and
# a basis of eigenvectors, whichever eigh returns:
#
#   d/deps sum_i f(w_i) = F'(eps) = V diag(f'(w)) V^T
#   dF'(eps)[h]         = V (D * (V^T h V)) V^T     (Daleckii-Krein)
#   D_ij                = (f'(w_i) - f'(w_j)) / (w_i - w_j),  f''(w_i) if w_i ~ w_j
#
# with f(x) = <s x>_+^2 for sign s = +1 / -1. At x = 0 both one-sided second
# derivatives are taken as 1 (half of 2), so the two halves always add up to
# the elastic tangent; jnp.maximum's tie rule gives 1/2 each at tr eps = 0
# (pure shear), hence _ramp_sq for the trace terms too.

def _ramp_d1(w, sign):
    """f'(w) for f(w) = <sign w>_+^2."""
    return 2.0 * sign * jnp.maximum(sign * w, 0.0)


def _ramp_d2(w, sign):
    """f''(w), 1 at w = 0."""
    return jnp.where(sign * w > 0, 2.0, jnp.where(w == 0, 1.0, 0.0))


@partial(jax.custom_jvp, nondiff_argnums=(1,))
def _ramp_sq(x, sign):
    """<sign x>_+^2 of a scalar."""
    return jnp.maximum(sign * x, 0.0) ** 2


@_ramp_sq.defjvp
def _ramp_sq_jvp(sign, primals, tangents):
    (x,), (t,) = primals, tangents
    return _ramp_sq(x, sign), _ramp_slope(x, sign) * t


@partial(jax.custom_jvp, nondiff_argnums=(1,))
def _ramp_slope(x, sign):
    """d/dx <sign x>_+^2."""
    return _ramp_d1(x, sign)


@_ramp_slope.defjvp
def _ramp_slope_jvp(sign, primals, tangents):
    (x,), (t,) = primals, tangents
    return _ramp_d1(x, sign), _ramp_d2(x, sign) * t


@partial(jax.custom_jvp, nondiff_argnums=(1,))
def _spectral_derivative(eps, sign):
    """F'(eps) = V diag(f'(w)) V^T."""
    w, V = jnp.linalg.eigh(eps)
    return (V * _ramp_d1(w, sign)) @ V.T


@_spectral_derivative.defjvp
def _spectral_derivative_jvp(sign, primals, tangents):
    (eps,), (h,) = primals, tangents
    w, V = jnp.linalg.eigh(eps)
    d1 = _ramp_d1(w, sign)
    dw = w[:, None] - w[None, :]
    close = jnp.abs(dw) <= 1e-10 * (jnp.max(jnp.abs(w)) + 1e-300)
    d2 = _ramp_d2(w, sign)
    D = jnp.where(close, 0.5 * (d2[:, None] + d2[None, :]),
                  (d1[:, None] - d1[None, :]) / jnp.where(close, 1.0, dw))
    return (V * d1) @ V.T, V @ (D * (V.T @ h @ V)) @ V.T


@partial(jax.custom_jvp, nondiff_argnums=(1,))
def _spectral_energy(eps, sign):
    """sum_i <sign w_i>_+^2 over the eigenvalues of eps."""
    w = jnp.linalg.eigvalsh(eps)
    return jnp.sum(jnp.maximum(sign * w, 0.0) ** 2)


@_spectral_energy.defjvp
def _spectral_energy_jvp(sign, primals, tangents):
    (eps,), (h,) = primals, tangents
    return _spectral_energy(eps, sign), jnp.sum(_spectral_derivative(eps, sign) * h)
