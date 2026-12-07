"""Abstract material-model interfaces."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Protocol, runtime_checkable

import jax.numpy as jnp


class MechanicalModel(ABC):
    """
    Stress-strain law as the FFT solver needs it: ``sigma = C : eps``.

    ``elastic_stiffness_tensor()`` is the constant elastic tensor. It is the
    tangent of a linear model, but only the virgin tensor of a nonlinear one
    (e.g. for the reference medium); those provide their own state-dependent
    ``stiffness_tensor``.
    """

    @abstractmethod
    def elastic_stiffness_tensor(self) -> jnp.ndarray:
        """(3, 3, 3, 3) elastic stiffness ``C_ijkl``."""
        ...


# Deprecated alias, kept for existing scripts and notebooks.
ConstitutiveModel = MechanicalModel


class TransportModel(ABC):
    """
    Linear rank-2 transport law ``flux = -K grad u`` as the scalar FFT solvers
    need it, with the storage ``capacity`` of the transient equation
    ``capacity du/dt + div(flux) = source``. Rank 2, so not a MechanicalModel.
    """

    capacity: float = 1.0

    @abstractmethod
    def transport_tensor(self) -> jnp.ndarray:
        """(3, 3) ``K_ij``, or (3, 3, Nv) for a per-voxel orientation."""
        ...


class ConductivityModel(TransportModel):
    """Fourier's law ``q = -K grad T``; ``capacity`` is the volumetric heat capacity rho c_p."""

    def transport_tensor(self) -> jnp.ndarray:
        return self.conductivity_tensor()

    @abstractmethod
    def conductivity_tensor(self) -> jnp.ndarray:
        """(3, 3) conductivity ``K_ij``."""
        ...


class DiffusivityModel(TransportModel):
    """Fick's law ``J = -D grad c``; ``capacity`` is 1 (concentration per volume)."""

    def transport_tensor(self) -> jnp.ndarray:
        return self.diffusivity_tensor()

    @abstractmethod
    def diffusivity_tensor(self) -> jnp.ndarray:
        """(3, 3) diffusivity ``D_ij``."""
        ...


@runtime_checkable
class PhaseFieldMaterial(Protocol):
    """Phase-field attributes (``k_res``, ``Gc``) on top of the elastic tensor; structural type."""

    k_res: float
    Gc:    float | None

    def elastic_stiffness_tensor(self) -> jnp.ndarray: ...
