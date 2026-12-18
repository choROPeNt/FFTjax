"""
Scalar transport problem ``capacity du/dt = div(K grad u) + s`` on a
phase-labelled periodic grid: heat conduction (ConductivityModel, u = T,
capacity rho c_p) or Fickian diffusion (DiffusivityModel, u = c, capacity 1),
picked by the material type. Steady homogenization with mixed gradient/flux
BC (``solve_transport``), backward-Euler transient steps
(``solve_transport_transient``) and the effective conductivity/diffusivity
(``effective_transport_tensor``).
"""

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

from dataclasses import dataclass
from dataclasses import field as dataclass_field
from typing import Any, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from fftjax.materialmodels.assembly import assemble_capacity_field, assemble_K_field
from fftjax.materialmodels.base import ConductivityModel, DiffusivityModel
from fftjax.operators.green import build_freq_grid
from fftjax.post.fields import macroscopic_transport_response, scalar_potential_field, vector_field_to_grid
from fftjax.problems.utils.incremental import IncrementResult, Observer, solve_path, solve_stepping
from fftjax.solvers.elliptic.scalar import ScalarTransportSolver
from fftjax.solvers.parabolic.scalar import BackwardEulerScalarSolver
from fftjax.solvers.types import EllipticSolution, SolveStatus

_ZERO_CONTROL = (0, 0, 0)

# material base -> (field name of u, symbol in the macroscopic keys)
QUANTITIES = {ConductivityModel: ("temperature", "T"), DiffusivityModel: ("concentration", "c")}


def quantity_of(materials: Sequence) -> tuple[str, str]:
    """``(name, symbol)`` of the transported quantity, from the (single) material family."""
    found = {q for base, q in QUANTITIES.items() for m in materials if isinstance(m, base)}
    if len(found) != 1 or not all(isinstance(m, tuple(QUANTITIES)) for m in materials):
        raise TypeError("materials must all be ConductivityModel or all DiffusivityModel, got "
                        + ", ".join(type(m).__name__ for m in materials))
    return found.pop()


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class TransportIncrement:
    """One transport increment (steady load step or transient time step); a pytree whose
    only leaves are the solution's, quantity and symbol are static."""

    solution: EllipticSolution
    quantity: str = dataclass_field(default="temperature", metadata={"static": True})  # u's field name
    symbol:   str = dataclass_field(default="T", metadata={"static": True})  # grad_T_bar, T_mean, ...

    @property
    def grad(self) -> jnp.ndarray:
        """(3, Nv) gradient of u."""
        return self.solution.grad

    @property
    def flux(self) -> jnp.ndarray:
        """(3, Nv) flux -K grad u (heat flux q, mass flux J)."""
        return self.solution.flux

    @property
    def u_prime(self) -> jnp.ndarray:
        """(Nv,) periodic part, u = grad_bar . x + u'; up to a constant when steady."""
        assert self.solution.potential is not None   # the transport solver always sets it
        return self.solution.potential

    @property
    def delta(self) -> jnp.ndarray:
        """(3, Nv) gradient correction (transient: grad u')."""
        return self.solution.delta

    @property
    def grad_bar(self) -> jnp.ndarray:
        """(3,) macroscopic gradient, flux-controlled entries solved."""
        return self.solution.grad_bar

    @property
    def converged(self) -> jnp.ndarray | bool:
        return self.solution.converged

    def statuses(self) -> dict[str, SolveStatus]:
        return {"cg": self.solution.status}

    def macroscopic(self) -> dict[str, Any]:
        """Homogenized gradient and flux (``grad_T_bar``/``grad_c_bar``, ``flux_bar``), mean/max of u'."""
        return macroscopic_transport_response(
            jnp.mean(self.grad, axis=-1), jnp.mean(self.flux, axis=-1),
            names=(f"grad_{self.symbol}_bar", "flux_bar"), scalars={self.symbol: self.u_prime},
        )

    def fields(self, n: Tuple[int, ...], L: Tuple[float, ...]) -> dict[str, np.ndarray]:
        """Gradient, flux, u' and the absolute u, named by the quantity, for the writer."""
        return {
            "gradient":                   vector_field_to_grid(self.grad, n).astype(np.float64),
            "flux":                       vector_field_to_grid(self.flux, n).astype(np.float64),
            f"{self.quantity}_fluctuation": np.asarray(self.u_prime).reshape(n).astype(np.float64),
            self.quantity:                scalar_potential_field(self.u_prime, self.grad_bar, n, L),
        }


def solve_transport(
    n:            Tuple[int, ...],
    L:            Tuple[float, ...],
    phase:        jnp.ndarray,
    materials:    list,
    grad_bar:     jnp.ndarray,
    stepping:     str = "single",
    control:      tuple[int, ...] | None = None,
    flux_goal:    jnp.ndarray | None = None,
    toler_lin:    float = 1e-6,
    maxiter_lin:  int = 1000,
    n_devices:    int | None = None,
    dt_step:      float | None = None,
    dt_init:      float = 0.1,
    dt_min:       float = 1e-4,
    dt_max:       float = 0.5,
    factor_inc:   float = 1.5,
    factor_dec:   float = 0.5,
    max_cutbacks: int = 5,
    max_steps:    int = 1000,
    observers:    Sequence[Observer] = (),
) -> list[IncrementResult[TransportIncrement]]:
    """
    Steady transport under a macroscopic gradient, optionally with mixed
    gradient/flux control and load stepping (as solve_elastic; for linear
    transport "single" suffices).

    Parameters
    ----------
    n, L        : grid shape and domain size
    phase       : (Nv,) int phase index
    materials   : ConductivityModel or DiffusivityModel per phase
    grad_bar    : (3,) macroscopic gradient at t = 1; flux-controlled entries ignored
    stepping    : "single", "fixed" or "automatic"
    control     : (3,) 0/1 mask, 1 = flux-controlled (None = pure gradient)
    flux_goal   : (3,) target flux, flux-controlled entries only (None = 0)
    toler_lin, maxiter_lin : CG tolerance and iteration cap
    n_devices   : device cap for domain decomposition (None = all)
    dt_step, dt_init, dt_min, dt_max, factor_inc, factor_dec, max_cutbacks, max_steps :
                  load-stepping controls (``dt_step`` required for "fixed")
    observers   : per-increment observers, see problems.utils.incremental

    Returns
    -------
    list[IncrementResult]; ``.solution`` is a TransportIncrement
    """
    quantity, symbol = quantity_of(materials)
    control = tuple(control) if control is not None else _ZERO_CONTROL
    solver = ScalarTransportSolver(n, build_freq_grid(n, L), control, toler_lin, maxiter_lin,
                                   n_devices=n_devices)
    K_field = assemble_K_field(materials, phase)

    def solve_fn(t: float):
        return TransportIncrement(solver.solve(K_field, t * grad_bar, flux_goal), quantity, symbol)

    return solve_stepping(
        solve_fn, stepping, observers, dt_step=dt_step,
        dt_init=dt_init, dt_min=dt_min, dt_max=dt_max, factor_inc=factor_inc,
        factor_dec=factor_dec, max_cutbacks=max_cutbacks, max_steps=max_steps,
    )


def solve_transport_transient(
    n:         Tuple[int, ...],
    L:         Tuple[float, ...],
    phase:     jnp.ndarray,
    materials: list,
    times:     Sequence[float] | np.ndarray,
    grad_bar:  jnp.ndarray | None = None,
    u_init:    jnp.ndarray | float = 0.0,
    source:    jnp.ndarray | float = 0.0,
    toler_lin: float = 1e-8,
    maxiter_lin: int = 1000,
    n_devices: int | None = None,
    observers: Sequence[Observer] = (),
) -> list[IncrementResult[TransportIncrement]]:
    """
    Transient ``capacity du/dt = div(K grad u) + s``, implicit (backward-Euler)
    steps to each entry of ``times``.

    Parameters
    ----------
    n, L      : grid shape and domain size
    phase     : (Nv,) int phase index
    materials : ConductivityModel (capacity rho c_p) or DiffusivityModel (capacity 1) per phase
    times     : increasing output times > 0; each is one step
    grad_bar  : (3,) macroscopic gradient, constant in time (None = 0)
    u_init    : (Nv,) or scalar initial u' (u itself when grad_bar = 0)
    source    : (Nv,) or scalar volumetric source s
    toler_lin, maxiter_lin : CG tolerance and iteration cap per step
    n_devices : device cap for domain decomposition (None = all)
    observers : per-increment observers, see problems.utils.incremental

    Returns
    -------
    list[IncrementResult]: the initial state as step 0 (t = 0, no solve), then one
    per entry of ``times``; ``.t`` is the time, ``.solution`` a TransportIncrement
    """
    quantity, symbol = quantity_of(materials)
    times = [float(t) for t in times]
    if not times or times[0] <= 0.0 or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError(f"times must be increasing and > 0, got {times}")

    Nv = int(np.prod(n))
    grad_bar = jnp.zeros(3) if grad_bar is None else jnp.asarray(grad_bar, dtype=float)
    solver = BackwardEulerScalarSolver(
        n, build_freq_grid(n, L), assemble_K_field(materials, phase),
        assemble_capacity_field(materials, phase), toler_lin, maxiter_lin, n_devices=n_devices,
    )
    state = {"u": jnp.broadcast_to(jnp.asarray(u_init, dtype=float), (Nv,)), "t": 0.0}

    def solve_fn(t: float):
        if t == state["t"]:
            sol = solver.state(grad_bar, state["u"])
        else:
            sol = solver.step(grad_bar, state["u"], t - state["t"], source)
        return TransportIncrement(sol, quantity, symbol)

    def advance(result: IncrementResult[TransportIncrement]) -> None:
        state["u"] = result.solution.u_prime
        state["t"] = result.t

    return solve_path(solve_fn, [0.0, *times], [advance, *observers], first_step=0)


def effective_transport_tensor(
    n:         Tuple[int, ...],
    L:         Tuple[float, ...],
    phase:     jnp.ndarray,
    materials: list,
    toler_lin: float = 1e-8,
    maxiter_lin: int = 1000,
    n_devices: int | None = None,
) -> np.ndarray:
    """(3, 3) effective conductivity/diffusivity: column j is ``-<flux>`` under ``grad_bar = e_j``."""
    quantity_of(materials)
    solver = ScalarTransportSolver(n, build_freq_grid(n, L), _ZERO_CONTROL, toler_lin, maxiter_lin,
                                   n_devices=n_devices)
    K_field = assemble_K_field(materials, phase)
    columns = []
    for j in range(3):
        sol = solver.solve(K_field, jnp.eye(3)[j])
        if not bool(sol.converged):
            raise RuntimeError(f"effective tensor: unit-gradient solve e_{j} did not converge")
        columns.append(-np.asarray(jnp.mean(sol.flux, axis=-1)))
    return np.stack(columns, axis=1)
