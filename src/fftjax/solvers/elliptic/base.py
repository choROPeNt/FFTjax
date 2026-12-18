"""Abstract interface of the periodic elliptic solvers (elasticity, conduction)."""

from __future__ import annotations

from abc import ABC, abstractmethod

from typing import TYPE_CHECKING

import jax.numpy as jnp

from fftjax.solvers.types import EllipticSolution

if TYPE_CHECKING:
    from fftjax.materialmodels.stiffness import StiffnessField


class EllipticSolver(ABC):
    """
    Periodic elliptic solve for one macroscopic load; scheme setup (grid,
    operators, ``control``, tolerances) goes in ``__init__``.

    ``control`` is a 0/1 mask shaped like ``grad_bar``, 1 = flux-controlled.
    """

    @abstractmethod
    def solve(
        self,
        K_field:   StiffnessField | jnp.ndarray,
        grad_bar:  jnp.ndarray,
        flux_goal: jnp.ndarray | None = None,
    ) -> EllipticSolution:
        """
        Parameters
        ----------
        K_field   : StiffnessField or (3, 3, 3, 3, Nv) stiffness, or (3, 3, Nv) conductivity
        grad_bar  : (3, 3) or (3,) macroscopic gradient; flux-controlled entries ignored
        flux_goal : macroscopic flux target, flux-controlled entries only (None = 0)
        """
        ...
