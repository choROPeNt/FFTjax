"""
Reference-medium-free compatibility projector for the Fourier-Galerkin scheme
(Vondrejc et al 2014; Lucarini, Upadhyay & Segurado 2022, sec. 3.3).

Not a special case of operators.green: no (lam0, mu0) reproduces it with that
operator's ansatz (see notes/FOURIER_GALERKIN.md).
"""

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

import jax
import jax.numpy as jnp

from fftjax.operators.green import FrequencyOperator, _sym_contractions, build_willot_freq, unit_frequencies


def build_galerkin_projection_operator(
    xi_flat: jnp.ndarray,
    scheme:  str = 'standard',
    dx:      tuple[float, ...] | None = None,
) -> jnp.ndarray:
    """
    Dense symmetric projector (81 floats per voxel; reference for
    GalerkinProjector's closed form) onto compatible (curl-free) fields; depends only on n = xi/|xi|:

        G_ijkl = 1/2 (d_ik n_j n_l + d_il n_j n_k + d_jk n_i n_l + d_jl n_i n_k) - n_i n_j n_k n_l

    Parameters
    ----------
    xi_flat : (3, Nv) frequencies from build_freq_grid
    scheme  : 'standard' or 'rotated' (as build_green_operator)
    dx      : voxel spacing, required for 'rotated'

    Returns
    -------
    G : (3, 3, 3, 3, Nv), zero at xi = 0
    """
    if scheme == 'rotated':
        if dx is None:
            raise ValueError("dx must be provided for scheme='rotated'")
        xi = build_willot_freq(xi_flat, dx)
    else:
        xi = xi_flat

    xi_sq = jnp.sum(xi ** 2, axis=0)
    safe  = xi_sq > 0
    xi_s  = jnp.where(safe, xi_sq, 1.0)
    n_hat = xi / jnp.sqrt(xi_s)[None, :]

    d  = jnp.eye(3)
    nn = jnp.einsum('iN,jN->ijN', n_hat, n_hat)
    G = 0.5 * (
        jnp.einsum('ik,jlN->ijklN', d, nn) +
        jnp.einsum('il,jkN->ijklN', d, nn) +
        jnp.einsum('jk,ilN->ijklN', d, nn) +
        jnp.einsum('jl,ikN->ijklN', d, nn)
    ) - jnp.einsum('iN,jN,kN,lN->ijklN', n_hat, n_hat, n_hat, n_hat)
    return jnp.where(safe[None, None, None, None, :], G, 0.0)


@jax.tree_util.register_pytree_node_class
class GalerkinProjector(FrequencyOperator):
    """
    Compatibility projector (no reference medium); closed form of
    ``build_galerkin_projection_operator``:

        G : x = 1/2 (s (x) n + n (x) s) - (n.x.n) n (x) n,   s = x.n + x^T.n
    """

    def __init__(self, n: tuple[int, ...], L: tuple[float, ...], scheme: str = 'rotated'):
        self.n, self.L, self.scheme = n, L, scheme
        self.n_hat = unit_frequencies(n, L, scheme)

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        """x, result: (3, 3, Nv) Fourier-space field."""
        n_hat = self.n_hat
        s = _sym_contractions(n_hat, x)
        nxn = jnp.sum(n_hat[:, None] * x * n_hat[None, :], axis=(0, 1))
        return (0.5 * (s[:, None] * n_hat[None, :] + n_hat[:, None] * s[None, :])
                - nxn * n_hat[:, None] * n_hat[None, :])


def build_galerkin_projector(
    n: tuple[int, ...],
    L: tuple[float, ...],
    scheme: str = 'rotated',
) -> GalerkinProjector:
    """
    GalerkinProjector for a grid; the materials-free counterpart of
    build_reference_green_operator.

    Parameters
    ----------
    n, L      : grid shape and domain size
    scheme    : 'standard' or 'rotated'
    """
    if scheme not in ('standard', 'rotated'):
        raise ValueError(f"unknown scheme {scheme!r}, expected 'standard' or 'rotated'")
    return GalerkinProjector(n, L, scheme=scheme)
