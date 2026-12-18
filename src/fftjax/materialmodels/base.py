"""Abstract material-model interfaces."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Protocol, runtime_checkable

import jax
import jax.numpy as jnp

from fftjax.materialmodels.tensors import mandel_to_tensor4, stress_and_mandel_tangent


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


class StatefulMechanicalModel(MechanicalModel):
    """
    Local law with history and/or damage coupling. One call for every such
    model, one voxel:

        stress(eps, state, d=None) -> (sigma, new_state)

    ``state`` is the tuple of the model's history variables, named by
    ``state_names`` and shaped ``state_shapes`` per voxel (``()`` for a model
    without history). ``d`` is the damage of a ``damageable`` model and None
    for the others; a mismatch raises, so a damageable model is never driven
    undegraded and a plain one never silently ignores a damage field.

    Tangents and the per-voxel field versions derive from ``stress``; fields
    carry the voxel axis last: eps (3, 3, Nv), state leaves (..., Nv), d (Nv,).
    """

    state_names:  tuple[str, ...] = ()
    state_shapes: tuple[tuple[int, ...], ...] = ()
    damageable:   bool = False

    @abstractmethod
    def stress(self, eps: jnp.ndarray, state: tuple, d: jnp.ndarray | None = None) -> tuple[jnp.ndarray, tuple]:
        """(3, 3) strain, state, damage -> (sigma (3, 3), new_state)."""
        ...

    def _check_damage(self, d) -> None:
        if self.damageable and d is None:
            raise TypeError(f"{type(self).__name__} is a phase-field material: pass its damage d")
        if not self.damageable and d is not None:
            raise TypeError(f"{type(self).__name__} has no damage coupling: d must be None")

    def init_state(self, Nv: int) -> tuple:
        """Zero state field: one (*shape, Nv) array per entry of ``state_names``."""
        return tuple(jnp.zeros((*shape, Nv)) for shape in self.state_shapes)

    def stress_and_tangent_mandel(self, eps, state: tuple, d=None) -> tuple[jnp.ndarray, jnp.ndarray, Any]:
        """``stress`` with the consistent tangent (jax.jacfwd) as a (6, 6) Mandel matrix."""
        return stress_and_mandel_tangent(lambda e: self.stress(e, state, d), eps)

    def stress_and_tangent(self, eps, state: tuple, d=None) -> tuple[jnp.ndarray, jnp.ndarray, Any]:
        """``stress`` with the consistent tangent as a (3, 3, 3, 3) tensor."""
        sigma, C6, new_state = self.stress_and_tangent_mandel(eps, state, d)
        return sigma, mandel_to_tensor4(C6), new_state

    def stiffness_tensor(self, eps, state: tuple, d=None) -> jnp.ndarray:
        """(3, 3, 3, 3) consistent tangent at (eps, state, d)."""
        return self.stress_and_tangent(eps, state, d)[1]

    def stress_and_tangent_field(self, eps_field, state: tuple, d_field=None) -> tuple[jnp.ndarray, jnp.ndarray, Any]:
        """
        ``stress_and_tangent_mandel`` per voxel: eps (3, 3, Nv), state leaves
        (..., Nv), d (Nv,) -> (sigma (3, 3, Nv), C6 (6, 6, Nv), new_state).
        """
        self._check_damage(d_field)
        eps_vox = jnp.moveaxis(eps_field, -1, 0)
        state_vox = tuple(jnp.moveaxis(s, -1, 0) for s in state)
        if d_field is None:
            out = jax.vmap(lambda e, s: self.stress_and_tangent_mandel(e, s))(eps_vox, state_vox)
        else:
            out = jax.vmap(self.stress_and_tangent_mandel)(eps_vox, state_vox, d_field)
        sigma_vox, C_vox, new_vox = out
        return (jnp.moveaxis(sigma_vox, 0, -1), jnp.moveaxis(C_vox, 0, -1),
                tuple(jnp.moveaxis(s, 0, -1) for s in new_vox))


def has_history(m: object) -> bool:
    """A model that carries state between increments (plasticity)."""
    return isinstance(m, StatefulMechanicalModel) and bool(m.state_names)


def is_damageable(m: object) -> bool:
    """A model whose stress takes the damage field itself (phase-field materials)."""
    return isinstance(m, StatefulMechanicalModel) and m.damageable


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
