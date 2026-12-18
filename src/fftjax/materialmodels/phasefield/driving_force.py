"""Crack driving force psi+ (energy split, per voxel) and the history variable H."""

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

import jax
import jax.numpy as jnp

from fftjax.materialmodels.phasefield.splits import get_split


def strain_energy_split(
    eps_loc: jnp.ndarray,
    lam_vox: jnp.ndarray | float,
    mu_vox: jnp.ndarray | float,
    split: str = "amor",
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """
    A split from materialmodels.phasefield.splits per voxel: (3, 3, Nv) and
    (Nv,) or scalar Lame parameters -> psi_pos, psi_neg (Nv,).

    psi_pos + psi_neg is the elastic energy; only psi_pos drives cracking.
    """
    eps_vox = eps_loc.transpose(2, 0, 1)
    lam_vox, mu_vox = jnp.asarray(lam_vox), jnp.asarray(mu_vox)
    in_axes = (0, 0 if lam_vox.ndim else None, 0 if mu_vox.ndim else None)
    return jax.vmap(get_split(split), in_axes=in_axes)(eps_vox, lam_vox, mu_vox)


def update_history_hybrid(
    H_prev: jnp.ndarray,
    psi_pos: jnp.ndarray,
    d_prev: jnp.ndarray,
    d_thres: float = 0.95,
) -> jnp.ndarray:
    """
    Hybrid irreversibility (Steinke & Kaliske 2019; Schneider & Kaestner 2025):

        H = psi+                 if d_prev < d_thres
        H = max(H_prev, psi+)    otherwise

    Locking H only once a point has cracked lets the process zone relax and
    avoids the over-wide zone of a pure damage-like lock.

    Returns
    -------
    H : (Nv,)
    """
    return jnp.where(d_prev >= d_thres, jnp.maximum(H_prev, psi_pos), psi_pos)
