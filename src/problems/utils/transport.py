"""
Shared driver of the scalar transport problems (problems.thermal,
problems.diffusion): steady homogenization, transient backward-Euler
stepping and the effective transport tensor. Each problem passes ``wrap``,
which names the EllipticSolution physically (ThermalIncrement, ...).
"""

import utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

from typing import Any, Callable, Sequence, Tuple

import jax.numpy as jnp
import numpy as np

from materialmodels.assembly import assemble_capacity_field, assemble_K_field
from operators.green import build_freq_grid
from problems.incremental import IncrementResult, Observer, solve_path, solve_stepping
from solvers.elliptic.scalar import ScalarTransportSolver
from solvers.parabolic.scalar import BackwardEulerScalarSolver
from solvers.types import EllipticSolution

_ZERO_CONTROL = (0, 0, 0)

Wrap = Callable[[EllipticSolution], Any]


def solve_steady(
    n:         Tuple[int, ...],
    L:         Tuple[float, ...],
    phase:     jnp.ndarray,
    materials: list,
    grad_bar:  jnp.ndarray,
    wrap:      Wrap,
    stepping:  str = "single",
    control:   Tuple[int, int, int] | None = None,
    flux_goal: jnp.ndarray | None = None,
    toler_lin: float = 1e-6,
    maxiter:   int = 1000,
    observers: Sequence[Observer] = (),
    **stepping_kw,
) -> list[IncrementResult]:
    """Steady solve at ``t * grad_bar`` per increment; parameters as problems.thermal.solve_thermal."""
    control = tuple(control) if control is not None else _ZERO_CONTROL
    solver = ScalarTransportSolver(n, build_freq_grid(n, L), control, toler_lin, maxiter)
    K_field = assemble_K_field(materials, phase)

    def solve_fn(t: float):
        return wrap(solver.solve(K_field, t * grad_bar, flux_goal))

    return solve_stepping(solve_fn, stepping, observers, **stepping_kw)


def solve_transient(
    n:         Tuple[int, ...],
    L:         Tuple[float, ...],
    phase:     jnp.ndarray,
    materials: list,
    times:     Sequence[float],
    wrap:      Wrap,
    grad_bar:  jnp.ndarray | None = None,
    u_init:    jnp.ndarray | float = 0.0,
    source:    jnp.ndarray | float = 0.0,
    toler_lin: float = 1e-8,
    maxiter:   int = 1000,
    observers: Sequence[Observer] = (),
) -> list[IncrementResult]:
    """
    The initial state as step 0 (t = 0, no solve), then backward-Euler steps
    to each of ``times`` (increasing, > 0); parameters as
    problems.thermal.solve_thermal_transient. The state u' advances in an
    internal observer that runs before ``observers``.
    """
    times = [float(t) for t in times]
    if not times or times[0] <= 0.0 or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError(f"times must be increasing and > 0, got {times}")

    Nv = int(np.prod(n))
    grad_bar = jnp.zeros(3) if grad_bar is None else jnp.asarray(grad_bar, dtype=float)
    solver = BackwardEulerScalarSolver(
        n, build_freq_grid(n, L), assemble_K_field(materials, phase),
        assemble_capacity_field(materials, phase), toler_lin, maxiter,
    )
    state = {"u": jnp.broadcast_to(jnp.asarray(u_init, dtype=float), (Nv,)), "t": 0.0}

    def solve_fn(t: float):
        if t == state["t"]:
            return wrap(solver.state(grad_bar, state["u"]))
        return wrap(solver.step(grad_bar, state["u"], t - state["t"], source))

    def advance(result: IncrementResult) -> None:
        state["u"] = result.solution.solution.potential
        state["t"] = result.t

    return solve_path(solve_fn, [0.0, *times], [advance, *observers], first_step=0)


def effective_tensor(
    n:         Tuple[int, ...],
    L:         Tuple[float, ...],
    phase:     jnp.ndarray,
    materials: list,
    toler_lin: float = 1e-8,
    maxiter:   int = 1000,
) -> np.ndarray:
    """
    (3, 3) effective conductivity/diffusivity from three unit-gradient
    solves: column j is ``-<flux>`` under ``grad_bar = e_j``.
    """
    solver = ScalarTransportSolver(n, build_freq_grid(n, L), _ZERO_CONTROL, toler_lin, maxiter)
    K_field = assemble_K_field(materials, phase)
    columns = []
    for j in range(3):
        sol = solver.solve(K_field, jnp.eye(3)[j])
        if not bool(sol.converged):
            raise RuntimeError(f"effective tensor: unit-gradient solve e_{j} did not converge")
        columns.append(-np.asarray(jnp.mean(sol.flux, axis=-1)))
    return np.stack(columns, axis=1)
