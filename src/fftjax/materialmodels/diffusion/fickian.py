"""
Fickian (linear) diffusivity, ``J = -D grad c``. Concentration is taken as
continuous across phase interfaces (equal solubility in every phase).
"""

from collections.abc import Sequence

import jax.numpy as jnp

from fftjax.materialmodels.base import DiffusivityModel
from fftjax.materialmodels.tensors import transverse_isotropic_tensor2


class DiffusivityIsotropic(DiffusivityModel):
    """
    Isotropic diffusivity ``D I``.

    Parameters
    ----------
    D    : diffusion coefficient
    name : display label
    """

    def __init__(self, D: float, name: str = ""):
        self.D    = float(D)
        self.name = name

    def diffusivity_tensor(self) -> jnp.ndarray:
        """(3, 3) diffusivity ``D_ij``."""
        return self.D * jnp.eye(3)

    def __repr__(self) -> str:
        tag = f" ({self.name})" if self.name else ""
        return f"DiffusivityIsotropic{tag}: D={self.D:.3g}"


class DiffusivityTransverseIsotropic(DiffusivityModel):
    """
    Transversely isotropic diffusivity ``D_T I + (D_L - D_T) d (x) d``.

    Parameters
    ----------
    D_L, D_T  : diffusivity along and across the fiber
    fiber_dir : (3,) direction (default Z), or (3, Nv) per-voxel field
    name      : display label
    """

    def __init__(self, D_L: float, D_T: float, fiber_dir: jnp.ndarray | Sequence[float] | None = None, name: str = ""):
        self.D_L = float(D_L)
        self.D_T = float(D_T)
        self.fiber_dir = (jnp.array([0.0, 0.0, 1.0]) if fiber_dir is None
                           else jnp.asarray(fiber_dir, dtype=float))
        self.name = name

    def diffusivity_tensor(self) -> jnp.ndarray:
        """Diffusivity along ``fiber_dir``: (3, 3), or (3, 3, Nv) for a per-voxel field."""
        return transverse_isotropic_tensor2(self.D_L, self.D_T, self.fiber_dir)

    def __repr__(self) -> str:
        tag = f" ({self.name})" if self.name else ""
        return f"DiffusivityTransverseIsotropic{tag}: D_L={self.D_L:.3g}  D_T={self.D_T:.3g}"
