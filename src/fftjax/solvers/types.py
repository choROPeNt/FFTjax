"""Solver result types shared by every problem."""

from __future__ import annotations

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

from typing import NamedTuple

import jax.numpy as jnp


class SolveStatus(NamedTuple):
    """
    Exit status of one iterative solve (CG, Newton, staggered, outer BC
    correction) -- what the monitor and stats tables report. A pytree.

    Inside an increment an inner solver's ``iterations`` are summed over all
    outer iterations; ``converged`` and ``residual`` are from the last one.

    Attributes
    ----------
    converged  : bool
    iterations : iterations run
    residual   : residual at exit in the solver's own stopping measure
                 (relative for CG; max|d_new - d_old| for the staggered
                 loop); NaN where the solver returns none
    """

    converged:  jnp.ndarray | bool
    iterations: jnp.ndarray | int
    residual:   jnp.ndarray | float

    def __bool__(self) -> bool:
        # A non-empty tuple is always truthy: refuse, so a status used where a
        # converged flag was expected fails instead of silently passing.
        raise TypeError("truth value of a SolveStatus is ambiguous; use .converged")


class EllipticSolution(NamedTuple):
    """
    One periodic elliptic solve, div(K grad u) = 0 with u = grad_bar . x + u'.
    Rank-agnostic: (3, 3, Nv) fields for elasticity, (3, Nv) for conduction.

    Attributes
    ----------
    grad      : gradient field (strain, temperature gradient)
    flux      : flux field (stress C:eps, heat flux -K grad T)
    delta     : gradient correction from the CG solve
    grad_bar  : macroscopic gradient, flux-controlled entries solved
    status    : SolveStatus of the CG solve
    potential : (Nv,) periodic fluctuation u', where the scheme solves for it
                (conduction); None otherwise
    """

    grad:      jnp.ndarray
    flux:      jnp.ndarray
    delta:     jnp.ndarray
    grad_bar:  jnp.ndarray
    status:    SolveStatus
    potential: jnp.ndarray | None = None

    @property
    def converged(self) -> jnp.ndarray | bool:
        return self.status.converged
