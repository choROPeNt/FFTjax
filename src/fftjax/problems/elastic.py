"""
Elastic problem: build C(x), pick a formulation, solve.

``solve_elastic`` is the entry point (single or load-stepped, always a list
of IncrementResult whose ``.solution`` is an ``ElasticIncrement``). Nonlinear
local laws go through problems.inelastic.
"""

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

from typing import Any, NamedTuple, Sequence, Tuple

import jax.numpy as jnp
import numpy as np

from fftjax.materialmodels.assembly import assemble_C_field
from fftjax.operators.galerkin import build_galerkin_projector
from fftjax.operators.green import build_freq_grid, build_reference_green_operator
from fftjax.post.fields import homogenize, macroscopic_response, mechanical_fields
from fftjax.problems.utils.incremental import IncrementResult, Observer, solve_stepping
from fftjax.solvers.batch import run_batched
from fftjax.solvers.elliptic.base import EllipticSolver
from fftjax.solvers.elliptic.vector.displacement_based import DisplacementBasedSolver
from fftjax.solvers.elliptic.vector.fourier_galerkin import FourierGalerkinSolver
from fftjax.solvers.elliptic.vector.lippmann_schwinger import LippmannSchwingerSolver
from fftjax.solvers.elliptic.vector.mixed_bc import _ZERO_CONTROL
from fftjax.solvers.types import EllipticSolution, SolveStatus

FORMULATIONS = ("lippmann_schwinger", "displacement", "fourier_galerkin")


class ElasticIncrement(NamedTuple):
    """One elasticity increment: an ``EllipticSolution`` under mechanics names."""

    solution: EllipticSolution

    @property
    def eps(self) -> jnp.ndarray:
        """(3, 3, Nv) strain."""
        return self.solution.grad

    @property
    def sigma(self) -> jnp.ndarray:
        """(3, 3, Nv) stress."""
        return self.solution.flux

    @property
    def delta(self) -> jnp.ndarray:
        """(3, 3, Nv) strain correction from the CG solve."""
        return self.solution.delta

    @property
    def eps_bar(self) -> jnp.ndarray:
        """(3, 3) macroscopic strain, stress-controlled entries solved."""
        return self.solution.grad_bar

    @property
    def converged(self) -> jnp.ndarray | bool:
        return self.solution.converged

    def statuses(self) -> dict[str, SolveStatus]:
        return {"cg": self.solution.status}

    def macroscopic(self) -> dict[str, Any]:
        """Homogenized response (``post.fields.macroscopic_response``)."""
        return macroscopic_response(*homogenize(self.eps, self.sigma))

    def fields(self, n: Tuple[int, ...], L: Tuple[float, ...]) -> dict[str, np.ndarray]:
        """Strain, stress, von Mises and displacement grids for the writer."""
        return mechanical_fields(self.eps, self.sigma, self.eps_bar, n, L)


def elastic_solver_from_op(
    formulation: str,
    n:           Tuple[int, ...],
    op:          Any,
    xi_flat:     jnp.ndarray | None,
    control:     Tuple[Tuple[int, ...], ...] = _ZERO_CONTROL,
    toler_lin:   float = 1e-6,
    maxiter_lin:     int = 1000,
    n_devices:   int | None = None,
    toler_outer: float | None = None,
    accel_outer: bool = False,
) -> EllipticSolver:
    """
    The ``EllipticSolver`` of a formulation around an operator built once:
    the reference Green operator (lippmann_schwinger) or Galerkin projector
    (fourier_galerkin); displacement needs only ``xi_flat``. ``toler_outer``:
    lippmann_schwinger's mixed-BC outer tolerance (None = its default);
    ``accel_outer``: Anderson on that outer loop (lippmann_schwinger only).
    """
    if formulation == "lippmann_schwinger":
        kw: dict[str, Any] = {} if toler_outer is None else {"toler_outer": toler_outer}
        return LippmannSchwingerSolver(n, op, control, toler_lin, maxiter_lin, n_devices=n_devices,
                                       accel_outer=accel_outer, **kw)
    if formulation == "displacement":
        assert xi_flat is not None, "the displacement formulation needs xi_flat"
        return DisplacementBasedSolver(n, xi_flat, control, toler_lin, maxiter_lin, n_devices=n_devices)
    if formulation == "fourier_galerkin":
        return FourierGalerkinSolver(n, op, control, toler_lin, maxiter_lin, n_devices=n_devices)
    raise ValueError(f"unknown formulation {formulation!r}, expected one of {FORMULATIONS}")


def build_elastic_solver(
    formulation: str,
    n:           Tuple[int, ...],
    L:           Tuple[float, ...],
    materials:   list,
    scheme:      str = "rotated",
    control:     Tuple[Tuple[int, ...], ...] = _ZERO_CONTROL,
    toler_lin:   float = 1e-6,
    maxiter_lin:     int = 1000,
    n_devices:   int | None = None,
) -> EllipticSolver:
    """The ``EllipticSolver`` of a formulation; parameters as ``solve_elastic``."""
    if formulation == "lippmann_schwinger":
        op = build_reference_green_operator(n, L, materials, scheme=scheme)
    elif formulation == "fourier_galerkin":
        op = build_galerkin_projector(n, L, scheme=scheme)
    else:
        op = None
    xi_flat = build_freq_grid(n, L) if formulation == "displacement" else None
    return elastic_solver_from_op(formulation, n, op, xi_flat, control, toler_lin, maxiter_lin, n_devices)


def _solve_elastic_step(
    n:           Tuple[int, ...],
    L:           Tuple[float, ...],
    phase:       jnp.ndarray,
    materials:   list,
    eps_bar:     jnp.ndarray,
    formulation: str = "lippmann_schwinger",
    scheme:      str = "rotated",
    control:     Tuple[Tuple[int, ...], ...] = _ZERO_CONTROL,
    stress_goal: jnp.ndarray | None = None,
    toler_lin:   float = 1e-6,
    maxiter_lin:     int = 1000,
    n_devices:   int | None = None,
) -> ElasticIncrement:
    """One solve at a fixed macroscopic strain; parameters as ``solve_elastic``."""
    solver = build_elastic_solver(formulation, n, L, materials, scheme, control,
                                  toler_lin, maxiter_lin, n_devices)
    C_field = assemble_C_field(materials, phase)
    return ElasticIncrement(solver.solve(C_field, eps_bar, stress_goal))


def solve_elastic_batch(
    n:           Tuple[int, ...],
    L:           Tuple[float, ...],
    phases:      jnp.ndarray,
    materials:   list,
    eps_bar:     jnp.ndarray,
    formulation: str = "displacement",
    scheme:      str = "rotated",
    control:     Tuple[Tuple[int, ...], ...] | None = None,
    stress_goal: jnp.ndarray | None = None,
    toler_lin:   float = 1e-6,
    maxiter_lin:     int = 1000,
    n_devices:   int | None = None,
) -> ElasticIncrement:
    """
    One solve per microstructure of a batch on one grid; parameters as
    ``solve_elastic``, with ``phases`` (B, Nv). The members are spread over
    ``n_devices`` devices and vmapped within each (solvers.batch.run_batched);
    every member is solved on one device, never domain-decomposed.

    Returns one ElasticIncrement whose fields carry a leading batch axis B.
    """
    control = control if control is not None else _ZERO_CONTROL
    if formulation == "lippmann_schwinger" and any(map(any, control)):
        # Its outer stress correction is a Python loop on a concrete residual.
        raise ValueError("mixed-BC lippmann_schwinger cannot be batched; use displacement "
                         "or fourier_galerkin")
    sg = jnp.zeros((3, 3)) if stress_goal is None else jnp.asarray(stress_goal)

    def one(phase, eps_bar, sg):
        # Built under the trace, so the frequency grid / Green operator are
        # computed in-graph instead of captured as constants. Within a device
        # the batched CG runs until its slowest member converges.
        solver = build_elastic_solver(formulation, n, L, materials, scheme, control,
                                      toler_lin, maxiter_lin, n_devices=1)
        return solver.solve(assemble_C_field(materials, phase), eps_bar, sg)

    sol = run_batched(one, (jnp.asarray(phases),), (jnp.asarray(eps_bar), sg), n_devices)
    return ElasticIncrement(sol)


def solve_elastic(
    n:            Tuple[int, ...],
    L:            Tuple[float, ...],
    phase:        jnp.ndarray,
    materials:    list,
    eps_bar:      jnp.ndarray,
    stepping:     str = "single",
    formulation:  str = "lippmann_schwinger",
    scheme:       str = "rotated",
    control:      Tuple[Tuple[int, ...], ...] | None = None,
    stress_goal:  jnp.ndarray | None = None,
    toler_lin:    float = 1e-6,
    maxiter_lin:      int = 1000,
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
) -> list[IncrementResult[ElasticIncrement]]:
    """
    Mechanical equilibrium on a phase-labelled periodic grid under a
    macroscopic strain, optionally with mixed strain/stress control and load stepping.

    Parameters
    ----------
    n, L        : grid shape and domain size
    phase       : (Nv,) int phase index
    materials   : material per phase
    eps_bar     : (3, 3) macroscopic strain at t = 1; stress-controlled entries ignored
    stepping    : "single" (one solve), "fixed" (increments of ``dt_step``) or
                  "automatic" (adaptive with cutbacks, see problems.utils.incremental)
    formulation : "lippmann_schwinger" (reference medium; mixed BC by outer
                  correction), "displacement" (true tangent, bordered CG) or
                  "fourier_galerkin" (no reference medium, DC-identity mixed BC)
    scheme      : "standard" or "rotated" (lippmann_schwinger, fourier_galerkin)
    control     : (3, 3) 0/1 mask, 1 = stress-controlled (None = pure strain)
    stress_goal : (3, 3) macroscopic target stress, stress-controlled entries only (None = 0)
    toler_lin, maxiter_lin : CG tolerance and iteration cap
    n_devices   : device cap for domain decomposition (None = all)
    dt_step, dt_init, dt_min, dt_max, factor_inc, factor_dec, max_cutbacks, max_steps :
                  load-stepping controls (``dt_step`` required for "fixed")
    observers   : per-increment observers (IncrementalWriter, Monitor,
                  StatsTable, callables), see problems.utils.incremental

    Returns
    -------
    list[IncrementResult], one per increment; ``.solution`` is a ElasticIncrement
    """
    control = control if control is not None else _ZERO_CONTROL

    def solve_fn(t: float) -> ElasticIncrement:
        return _solve_elastic_step(
            n, L, phase, materials, t * eps_bar,
            formulation=formulation, scheme=scheme, control=control,
            stress_goal=stress_goal, toler_lin=toler_lin, maxiter_lin=maxiter_lin,
            n_devices=n_devices,
        )

    return solve_stepping(
        solve_fn, stepping, observers, dt_step=dt_step,
        dt_init=dt_init, dt_min=dt_min, dt_max=dt_max, factor_inc=factor_inc,
        factor_dec=factor_dec, max_cutbacks=max_cutbacks, max_steps=max_steps,
    )


