"""
Thermal (heat conduction) problem on a phase-labelled periodic grid:
steady homogenization with mixed gradient/flux BC (``solve_thermal``), the
transient heat equation ``rho c_p dT/dt = div(K grad T) + s``
(``solve_thermal_transient``) and the effective conductivity
(``effective_conductivity``). Mechanics of both in problems.utils.transport.
"""

import utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

from typing import Any, NamedTuple, Sequence, Tuple

import jax.numpy as jnp
import numpy as np

from post.fields import macroscopic_transport_response, scalar_potential_field, vector_field_to_grid
from problems.incremental import IncrementResult, Observer
from problems.utils.transport import effective_tensor, solve_steady, solve_transient
from solvers.types import EllipticSolution, SolveStatus


class ThermalIncrement(NamedTuple):
    """One conduction increment (steady load step or transient time step)."""

    solution: EllipticSolution

    @property
    def grad_T(self) -> jnp.ndarray:
        """(3, Nv) temperature gradient."""
        return self.solution.grad

    @property
    def flux(self) -> jnp.ndarray:
        """(3, Nv) heat flux q = -K grad T."""
        return self.solution.flux

    @property
    def T_prime(self) -> jnp.ndarray:
        """(Nv,) periodic part, T = grad_T_bar . x + T'; up to a constant when steady."""
        return self.solution.potential

    @property
    def delta(self) -> jnp.ndarray:
        """(3, Nv) gradient correction (transient: grad T')."""
        return self.solution.delta

    @property
    def grad_T_bar(self) -> jnp.ndarray:
        """(3,) macroscopic gradient, flux-controlled entries solved."""
        return self.solution.grad_bar

    @property
    def converged(self) -> jnp.ndarray:
        return self.solution.converged

    def statuses(self) -> dict[str, SolveStatus]:
        return {"cg": self.solution.status}

    def macroscopic(self) -> dict[str, Any]:
        """Homogenized gradient and flux, plus ``T_mean``/``T_max`` of T'."""
        return macroscopic_transport_response(
            jnp.mean(self.grad_T, axis=-1), jnp.mean(self.flux, axis=-1),
            names=("grad_T_bar", "flux_bar"), scalars={"T": self.T_prime},
        )

    def fields(self, n: Tuple[int, ...], L: Tuple[float, ...]) -> dict[str, np.ndarray]:
        """Gradient, flux, T' and the absolute temperature for the writer."""
        return {
            "gradient":                vector_field_to_grid(self.grad_T, n).astype(np.float64),
            "flux":                    vector_field_to_grid(self.flux, n).astype(np.float64),
            "temperature_fluctuation": np.asarray(self.T_prime).reshape(n).astype(np.float64),
            "temperature":             scalar_potential_field(self.T_prime, self.grad_T_bar, n, L),
        }


def solve_thermal(
    n:            Tuple[int, ...],
    L:            Tuple[float, ...],
    phase:        jnp.ndarray,
    materials:    list,
    grad_T_bar:   jnp.ndarray,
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
    Steady-state conduction under a macroscopic gradient, optionally with
    mixed gradient/flux control and load stepping (as solve_mechanics; for
    linear conduction "single" suffices).

    Parameters
    ----------
    n, L        : grid shape and domain size
    phase       : (Nv,) int phase index
    materials   : ConductivityModel per phase
    grad_T_bar  : (3,) macroscopic gradient at t = 1; flux-controlled entries ignored
    stepping    : "single", "fixed" or "automatic"
    control     : (3,) 0/1 mask, 1 = flux-controlled (None = pure gradient)
    flux_goal   : (3,) target flux, flux-controlled entries only (None = 0)
    toler_lin, maxiter : CG tolerance and iteration cap
    dt, dt_init, dt_min, dt_max, factor_inc, factor_dec, max_cutbacks, max_steps :
                  load-stepping controls
    observers   : per-increment observers, see problems.incremental

    Returns
    -------
    list[IncrementResult]; ``.solution`` is a ThermalIncrement
    """
    return solve_steady(
        n, L, phase, materials, grad_T_bar, ThermalIncrement, stepping, control, flux_goal,
        toler_lin, maxiter, observers, dt=dt, dt_init=dt_init, dt_min=dt_min, dt_max=dt_max,
        factor_inc=factor_inc, factor_dec=factor_dec, max_cutbacks=max_cutbacks, max_steps=max_steps,
    )


def solve_thermal_transient(
    n:          Tuple[int, ...],
    L:          Tuple[float, ...],
    phase:      jnp.ndarray,
    materials:  list,
    times:      Sequence[float],
    grad_T_bar: jnp.ndarray | None = None,
    T_init:     jnp.ndarray | float = 0.0,
    source:     jnp.ndarray | float = 0.0,
    toler_lin:  float = 1e-8,
    maxiter:    int = 1000,
    observers:  Sequence[Observer] = (),
) -> list[IncrementResult]:
    """
    Transient heat equation ``rho c_p dT/dt = div(K grad T) + s``, implicit
    (backward-Euler) steps to each entry of ``times``.

    Parameters
    ----------
    n, L       : grid shape and domain size
    phase      : (Nv,) int phase index
    materials  : ConductivityModel per phase; ``capacity`` is rho c_p
    times      : increasing output times > 0; each is one step
    grad_T_bar : (3,) macroscopic gradient, constant in time (None = 0)
    T_init     : (Nv,) or scalar initial T' (the temperature itself when grad_T_bar = 0)
    source     : (Nv,) or scalar volumetric heat source s
    toler_lin, maxiter : CG tolerance and iteration cap per step
    observers  : per-increment observers, see problems.incremental

    Returns
    -------
    list[IncrementResult]: the initial state as step 0 (t = 0), then one per
    entry of ``times``; ``.t`` is the time, ``.solution`` a ThermalIncrement
    """
    return solve_transient(n, L, phase, materials, times, ThermalIncrement, grad_T_bar,
                           T_init, source, toler_lin, maxiter, observers)


def effective_conductivity(
    n:         Tuple[int, ...],
    L:         Tuple[float, ...],
    phase:     jnp.ndarray,
    materials: list,
    toler_lin: float = 1e-8,
    maxiter:   int = 1000,
) -> np.ndarray:
    """(3, 3) effective conductivity K_eff, from three unit-gradient solves."""
    return effective_tensor(n, L, phase, materials, toler_lin, maxiter)
