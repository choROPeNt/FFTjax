"""
Inelastic problem: a stateful (plastic) microstructure driven along a
macroscopic load path. ``solve_inelastic`` assembles the materials, carries the
plastic state and the Newton warm start from one load point to the next and
returns one ``InelasticIncrement`` per point; each point is one
solvers.elliptic.vector.displacement_based_nonlinear solve. The linear elastic
problem is problems.elastic.
"""

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

from typing import Any, Callable, NamedTuple, Sequence, Tuple
from math import prod

import jax.numpy as jnp
import numpy as np

from fftjax.materialmodels.assembly import assemble_local_update
from fftjax.operators.green import build_freq_grid
from fftjax.post.fields import homogenize, macroscopic_response, mechanical_fields
from fftjax.problems.utils.incremental import IncrementResult, Observer, solve_path
from fftjax.solvers.elliptic.vector.displacement_based_nonlinear import (
    build_newton_kernels, solve_displacement_based_nonlinear,
)
from fftjax.solvers.types import SolveStatus


class InelasticIncrement(NamedTuple):
    """
    One Newton solve of a stateful (plastic) material at one load point.

    Attributes
    ----------
    eps, sigma : (3, 3, Nv) strain and stress
    eps_p      : (3, 3, Nv) plastic strain, ``state[0]``
    eps_bar    : (3, 3) macroscopic strain reached (stress-controlled entries solved)
    state      : material state ``(eps_p, alpha)``; on non-convergence the
                 last converged one (see solve_displacement_based_nonlinear)
    converged  : Newton converged within maxiter_nr
    n_iter     : Newton iterations run
    residual   : relative Newton residual of the returned strain (NaN if not given)
    """

    eps:       jnp.ndarray
    sigma:     jnp.ndarray
    eps_p:     jnp.ndarray
    eps_bar:   jnp.ndarray
    state:     tuple
    converged: bool
    n_iter:    int
    residual:  float = float("nan")

    def statuses(self) -> dict[str, SolveStatus]:
        return {"newton": SolveStatus(self.converged, self.n_iter, self.residual)}

    def macroscopic(self) -> dict[str, Any]:
        """Homogenized response (``post.fields.macroscopic_response``)."""
        return macroscopic_response(*homogenize(self.eps, self.sigma))

    def fields(self, n: Tuple[int, ...], L: Tuple[float, ...]) -> dict[str, np.ndarray]:
        """``ElasticIncrement.fields`` plus the accumulated plastic strain ``strain_p``."""
        fields = mechanical_fields(self.eps, self.sigma, self.eps_bar, n, L)
        fields["strain_p"] = np.asarray(self.state[1]).reshape(n).astype(np.float64)
        return fields


def solve_inelastic(
    n:           Tuple[int, ...],
    L:           Tuple[float, ...],
    phase:       jnp.ndarray,
    materials:   list,
    eps_bar:     Callable[[float], jnp.ndarray | np.ndarray],
    path:        Sequence[float] | np.ndarray,
    control:     Tuple[Tuple[int, ...], ...] | None = None,
    stress_goal: jnp.ndarray | None = None,
    toler_lin:   float = 1e-6,
    maxiter_lin: int = 1000,
    toler_nr:    float = 1e-8,
    maxiter_nr:  int = 50,
    line_search: int = 0,
    linear_solver: str = "cg",
    n_devices:   int | None = None,
    observers:   Sequence[Observer] = (),
) -> list[IncrementResult[InelasticIncrement]]:
    """
    Load path of a stateful microstructure: one Newton solve per entry of ``path``,
    the plastic state carried forward, each solve warm-started from the previous
    strain. A non-converged point ends the path (problems.utils.incremental.solve_path).

    Parameters
    ----------
    n, L        : grid shape and domain size
    phase       : (Nv,) int phase index
    materials   : material per phase, any mix of elastic and plastic
                  (materialmodels.assembly.assemble_local_update)
    eps_bar     : load parameter t -> (3, 3) macroscopic strain; stress-controlled
                  entries ignored
    path        : load parameter values, e.g. a load / unload / reload cycle
    control     : (3, 3) 0/1 mask, 1 = stress-controlled (None = pure strain)
    stress_goal : (3, 3) target stress of the stress-controlled entries (None = 0)
    toler_lin, maxiter_lin : tolerance and iteration cap of the linear solve per Newton step
    toler_nr, maxiter_nr   : Newton tolerance and iteration cap
    line_search   : backtracking steps per Newton iteration (0 = off)
    linear_solver : "cg", "cg_best", "gmres" or "bicgstab"
    n_devices     : device cap for domain decomposition (None = all)
    observers   : per-increment observers, see problems.utils.incremental

    Returns
    -------
    list[IncrementResult]; ``.t`` the load parameter, ``.solution`` an InelasticIncrement
    """
    Nv = prod(n)
    xi_flat = build_freq_grid(n, L)
    local_update, state0 = assemble_local_update(materials, phase)
    kernels = build_newton_kernels(
        n, local_update, control=control, maxiter_lin=maxiter_lin,
        n_devices=n_devices, linear_solver=linear_solver)
    mask = jnp.zeros((3, 3)) if control is None else jnp.asarray(control, dtype=float)
    preload = stress_goal is not None and bool(jnp.any(stress_goal))
    carry = {"state": state0, "eps": jnp.zeros((3, 3, Nv)), "first": True}

    def solve_fn(t: float) -> InelasticIncrement:
        first, carry["first"] = carry["first"], False
        eps_bar_t = jnp.asarray(eps_bar(t))
        if first and t == 0.0 and not preload:
            # the virgin state: eps = sigma = 0 solves it exactly
            sol = InelasticIncrement(eps=jnp.zeros((3, 3, Nv)), sigma=jnp.zeros((3, 3, Nv)),
                                     eps_p=carry["state"][0], eps_bar=jnp.zeros((3, 3)),
                                     state=carry["state"], converged=True, n_iter=0)
        else:
            # Warm start: the previous strain minus this point's strain-controlled
            # baseline (zero-mean), and its macro strain on the stress-controlled
            # entries. Without it Newton does not converge deep in plasticity.
            eps0 = jnp.ones((3, 3, Nv)) * (eps_bar_t * (1.0 - mask))[:, :, None]
            eps, sigma, state, converged, n_iter, residual = solve_displacement_based_nonlinear(
                n, xi_flat, eps_bar_t, local_update, carry["state"],
                delta_init=carry["eps"] - eps0, control=control, stress_goal=stress_goal,
                eps_bar_free_init=jnp.mean(carry["eps"], axis=-1) * mask,
                kernels=kernels, return_residual=True,
                toler_lin=toler_lin, maxiter_lin=maxiter_lin, toler_nr=toler_nr,
                maxiter_nr=maxiter_nr, line_search=line_search, linear_solver=linear_solver,
                n_devices=n_devices,
            )
            sol = InelasticIncrement(eps=eps, sigma=sigma, eps_p=state[0],
                                     eps_bar=jnp.mean(eps, axis=-1), state=state,
                                     converged=converged, n_iter=n_iter, residual=float(residual))
        carry["eps"], carry["state"] = sol.eps, sol.state
        return sol

    return solve_path(solve_fn, list(path), list(observers), first_step=0)
