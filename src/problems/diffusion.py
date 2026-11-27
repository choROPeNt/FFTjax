"""
Diffusion (Fickian mass transport) problem on a phase-labelled periodic
grid: steady homogenization with mixed gradient/flux BC
(``solve_diffusion``), the transient equation ``dc/dt = div(D grad c) + s``
(``solve_diffusion_transient``) and the effective diffusivity
(``effective_diffusivity``). The same scalar transport as problems.thermal
(problems.utils.transport); concentration is continuous across phases.
"""

import utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

from typing import Any, NamedTuple, Sequence, Tuple

import jax.numpy as jnp
import numpy as np

from post.fields import macroscopic_transport_response, scalar_potential_field, vector_field_to_grid
from problems.incremental import IncrementResult, Observer
from problems.utils.transport import effective_tensor, solve_steady, solve_transient
from solvers.types import EllipticSolution, SolveStatus


class DiffusionIncrement(NamedTuple):
    """One diffusion increment (steady load step or transient time step)."""

    solution: EllipticSolution

    @property
    def grad_c(self) -> jnp.ndarray:
        """(3, Nv) concentration gradient."""
        return self.solution.grad

    @property
    def flux(self) -> jnp.ndarray:
        """(3, Nv) mass flux J = -D grad c."""
        return self.solution.flux

    @property
    def c_prime(self) -> jnp.ndarray:
        """(Nv,) periodic part, c = grad_c_bar . x + c'; up to a constant when steady."""
        return self.solution.potential

    @property
    def delta(self) -> jnp.ndarray:
        """(3, Nv) gradient correction (transient: grad c')."""
        return self.solution.delta

    @property
    def grad_c_bar(self) -> jnp.ndarray:
        """(3,) macroscopic gradient, flux-controlled entries solved."""
        return self.solution.grad_bar

    @property
    def converged(self) -> jnp.ndarray:
        return self.solution.converged

    def statuses(self) -> dict[str, SolveStatus]:
        return {"cg": self.solution.status}

    def macroscopic(self) -> dict[str, Any]:
        """Homogenized gradient and flux, plus ``c_mean``/``c_max`` of c'."""
        return macroscopic_transport_response(
            jnp.mean(self.grad_c, axis=-1), jnp.mean(self.flux, axis=-1),
            names=("grad_c_bar", "flux_bar"), scalars={"c": self.c_prime},
        )

    def fields(self, n: Tuple[int, ...], L: Tuple[float, ...]) -> dict[str, np.ndarray]:
        """Gradient, flux, c' and the absolute concentration for the writer."""
        return {
            "gradient":                  vector_field_to_grid(self.grad_c, n).astype(np.float64),
            "flux":                      vector_field_to_grid(self.flux, n).astype(np.float64),
            "concentration_fluctuation": np.asarray(self.c_prime).reshape(n).astype(np.float64),
            "concentration":             scalar_potential_field(self.c_prime, self.grad_c_bar, n, L),
        }


def solve_diffusion(
    n:            Tuple[int, ...],
    L:            Tuple[float, ...],
    phase:        jnp.ndarray,
    materials:    list,
    grad_c_bar:   jnp.ndarray,
    stepping:     str = "single",
    control:      Tuple[int, int, int] | None = None,
    flux_goal:    jnp.ndarray | None = None,
    toler_lin:    float = 1e-6,
    maxiter:      int = 1000,
    dt:           float | None = None,
    dt_init:      float = 0.1,
    dt_min:       float = 1e-4,
    dt_max:       float = 0.5,
    factor_inc:   float = 1.5,
    factor_dec:   float = 0.5,
    max_cutbacks: int = 5,
    max_steps:    int = 1000,
    observers:    Sequence[Observer] = (),
) -> list[IncrementResult]:
    """
    Steady diffusion under a macroscopic concentration gradient; parameters
    as problems.thermal.solve_thermal with DiffusivityModel materials.

    Returns
    -------
    list[IncrementResult]; ``.solution`` is a DiffusionIncrement
    """
    return solve_steady(
        n, L, phase, materials, grad_c_bar, DiffusionIncrement, stepping, control, flux_goal,
        toler_lin, maxiter, observers, dt=dt, dt_init=dt_init, dt_min=dt_min, dt_max=dt_max,
        factor_inc=factor_inc, factor_dec=factor_dec, max_cutbacks=max_cutbacks, max_steps=max_steps,
    )


def solve_diffusion_transient(
    n:          Tuple[int, ...],
    L:          Tuple[float, ...],
    phase:      jnp.ndarray,
    materials:  list,
    times:      Sequence[float],
    grad_c_bar: jnp.ndarray | None = None,
    c_init:     jnp.ndarray | float = 0.0,
    source:     jnp.ndarray | float = 0.0,
    toler_lin:  float = 1e-8,
    maxiter:    int = 1000,
    observers:  Sequence[Observer] = (),
) -> list[IncrementResult]:
    """
    Transient Fickian diffusion ``dc/dt = div(D grad c) + s``, implicit
    steps to each entry of ``times``; parameters as
    problems.thermal.solve_thermal_transient (``c_init`` for ``T_init``).

    Returns
    -------
    list[IncrementResult]: the initial state as step 0 (t = 0), then one per
    entry of ``times``; ``.t`` is the time, ``.solution`` a DiffusionIncrement
    """
    return solve_transient(n, L, phase, materials, times, DiffusionIncrement, grad_c_bar,
                           c_init, source, toler_lin, maxiter, observers)


def effective_diffusivity(
    n:         Tuple[int, ...],
    L:         Tuple[float, ...],
    phase:     jnp.ndarray,
    materials: list,
    toler_lin: float = 1e-8,
    maxiter:   int = 1000,
) -> np.ndarray:
    """(3, 3) effective diffusivity D_eff, from three unit-gradient solves."""
    return effective_tensor(n, L, phase, materials, toler_lin, maxiter)
