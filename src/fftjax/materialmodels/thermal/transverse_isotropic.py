"""Transversely isotropic (fiber-reinforced) thermal conductivity."""

from collections.abc import Sequence

import jax.numpy as jnp

from fftjax.materialmodels.base import ConductivityModel
from fftjax.materialmodels.tensors import transverse_isotropic_tensor2


class ThermalConductivityTransverseIsotropic(ConductivityModel):
    """
    Transversely isotropic conductivity ``k_T I + (k_L - k_T) d (x) d``,
    reference fiber axis Z (as TransverseIsotropic).

    Parameters
    ----------
    k_L, k_T  : conductivity along and across the fiber
    fiber_dir : (3,) direction (default Z), or (3, Nv) per-voxel field over
                the whole grid, which makes conductivity_tensor() (3, 3, Nv)
    name      : display label
    rho_cp    : volumetric heat capacity, used by transient solves only
    """

    def __init__(
        self,
        k_L: float,
        k_T: float,
        fiber_dir: jnp.ndarray | Sequence[float] | None = None,
        name: str = "",
        rho_cp: float = 1.0,
    ):
        self.k_L = float(k_L)
        self.k_T = float(k_T)
        self.fiber_dir = (jnp.array([0.0, 0.0, 1.0]) if fiber_dir is None
                           else jnp.asarray(fiber_dir, dtype=float))
        self.name = name
        self.capacity = float(rho_cp)

    def conductivity_tensor(self) -> jnp.ndarray:
        """Conductivity along ``fiber_dir``: (3, 3), or (3, 3, Nv) for a per-voxel field."""
        return transverse_isotropic_tensor2(self.k_L, self.k_T, self.fiber_dir)

    def conductivity_tensor_rotated(self, fiber_dir: jnp.ndarray) -> jnp.ndarray:
        """(3, 3) conductivity with the fiber along ``fiber_dir``."""
        return transverse_isotropic_tensor2(self.k_L, self.k_T, fiber_dir)

    def conductivity_field_oriented(self, orientations: jnp.ndarray) -> jnp.ndarray:
        """Conductivity per voxel: (3, Nv) -> (3, 3, Nv)."""
        return transverse_isotropic_tensor2(self.k_L, self.k_T, orientations)

    def __repr__(self) -> str:
        tag = f" ({self.name})" if self.name else ""
        return (f"ThermalConductivityTransverseIsotropic{tag}: k_L={self.k_L:.3g}  "
                f"k_T={self.k_T:.3g}  rho_cp={self.capacity:.3g}")
