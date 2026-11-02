"""
Thermal (steady-state conduction) problem: build K(x), solve with mixed
gradient/flux BC. One formulation, a direct CG solve (no reference-medium
scheme exists for this equation). Writes the periodic fluctuation T', not T.
"""

import utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

from typing import Any, NamedTuple, Sequence, Tuple

import jax.numpy as jnp
import numpy as np

from materialmodels.assembly import assemble_K_field
from operators.green import build_freq_grid
from post.fields import macroscopic_thermal_response, vector_field_to_grid
from problems.incremental import IncrementResult, Observer, solve_stepping
from solvers.elliptic.scalar import ThermalConductionSolver
from solvers.types import EllipticSolution, SolveStatus

_ZERO_CONTROL = (0, 0, 0)


class ThermalIncrement(NamedTuple):
    """One conduction increment: an ``EllipticSolution`` under thermal names."""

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
        """(Nv,) periodic fluctuation; T = grad_T_bar . x + T', up to a constant."""
        return self.solution.potential

    @property
    def delta(self) -> jnp.ndarray:
        """(3, Nv) gradient correction from the CG solve."""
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
        """Homogenized response (``post.fields.macroscopic_thermal_response``)."""
        return macroscopic_thermal_response(jnp.mean(self.grad_T, axis=-1),
                                            jnp.mean(self.flux, axis=-1))

    def fields(self, n: Tuple[int, ...], L: Tuple[float, ...]) -> dict[str, np.ndarray]:
        """Gradient, flux and T' grids for the writer."""
        return {
            "gradient":                vector_field_to_grid(self.grad_T, n).astype(np.float64),
            "flux":                    vector_field_to_grid(self.flux, n).astype(np.float64),
            "temperature_fluctuation": np.asarray(self.T_prime).reshape(n).astype(np.float64),
        }


def _solve_thermal_step(
    n:          Tuple[int, ...],
    L:          Tuple[float, ...],
    phase:      jnp.ndarray,
    materials:  list,
    grad_T_bar: jnp.ndarray,
    control:    Tuple[int, int, int] = _ZERO_CONTROL,
    flux_goal:  jnp.ndarray | None = None,
    toler_lin:  float = 1e-6,
    maxiter:    int = 1000,
) -> ThermalIncrement:
    """One solve at a fixed macroscopic gradient; parameters as ``solve_thermal``."""
    solver = ThermalConductionSolver(n, build_freq_grid(n, L), control, toler_lin, maxiter)
    return ThermalIncrement(solver.solve(assemble_K_field(materials, phase), grad_T_bar, flux_goal))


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
    Steady-state conduction on a phase-labelled periodic grid under a
    macroscopic gradient, optionally with mixed gradient/flux control and
    load stepping (as solve_mechanics; for linear conduction "single" suffices).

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
    control = tuple(control) if control is not None else _ZERO_CONTROL

    def solve_fn(t: float) -> ThermalIncrement:
        return _solve_thermal_step(
            n, L, phase, materials, t * grad_T_bar,
            control=control, flux_goal=flux_goal, toler_lin=toler_lin, maxiter=maxiter,
        )

    return solve_stepping(
        solve_fn, stepping, observers, dt=dt,
        dt_init=dt_init, dt_min=dt_min, dt_max=dt_max, factor_inc=factor_inc,
        factor_dec=factor_dec, max_cutbacks=max_cutbacks, max_steps=max_steps,
    )
