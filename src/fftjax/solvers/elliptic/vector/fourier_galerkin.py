"""Fourier-Galerkin elastic scheme (no reference medium)."""

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

from typing import Tuple

import jax.numpy as jnp

from fftjax.materialmodels.stiffness import StiffnessField
from fftjax.solvers.elliptic.base import EllipticSolver
from fftjax.operators.galerkin import GalerkinProjector
from fftjax.solvers.elliptic.vector.mixed_bc import _ZERO_CONTROL, solve_mixed_bc_dc_identity
from fftjax.solvers.types import EllipticSolution, SolveStatus


def solve_fourier_galerkin(
    n:                 Tuple[int, ...],
    C_field:           StiffnessField | jnp.ndarray,
    galerkin_op:       GalerkinProjector,
    eps_bar:           jnp.ndarray,
    control:           Tuple[Tuple[int, ...], ...] | None = None,
    macro_stress_goal: jnp.ndarray | None = None,
    toler_lin:         float = 1e-4,
    maxiter:           int = 1000,
    n_devices:       int | None = None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, SolveStatus]:
    """
    Fourier-Galerkin scheme (Vondrejc et al 2014; Lucarini, Upadhyay & Segurado
    2022, alg. 5) with mixed strain/stress BC: ``solve_mixed_bc_dc_identity``
    with a GalerkinProjector.

    Parameters
    ----------
    n                 : grid shape (nx, ny, nz)
    C_field           : StiffnessField or (3, 3, 3, 3, Nv) stiffness or tangent
    galerkin_op       : GalerkinProjector for this grid
    eps_bar           : (3, 3) macroscopic strain; stress-controlled entries ignored
    control           : (3, 3) 0/1 mask, 1 = stress-controlled (None = pure strain)
    macro_stress_goal : (3, 3) target stress, stress-controlled entries only (None = 0)
    toler_lin, maxiter: CG tolerance and iteration cap
    n_devices         : device cap for domain decomposition (None = all)

    Returns
    -------
    eps, sigma, delta : (3, 3, Nv) strain, stress, strain correction
    eps_bar_out       : (3, 3) macroscopic strain, stress-controlled entries solved
    status            : SolveStatus of the CG solve
    """
    control = control if control is not None else _ZERO_CONTROL
    macro_stress_goal = jnp.zeros((3, 3)) if macro_stress_goal is None else macro_stress_goal
    return solve_mixed_bc_dc_identity(
        n, C_field, galerkin_op, control, eps_bar, macro_stress_goal, toler_lin, maxiter,
        n_devices=n_devices,
    )


class FourierGalerkinSolver(EllipticSolver):
    """EllipticSolver for ``solve_fourier_galerkin``; mixed BC via ``control``."""

    def __init__(
        self,
        n:           Tuple[int, ...],
        galerkin_op: GalerkinProjector,
        control:     Tuple[Tuple[int, ...], ...] | None = None,
        toler_lin:   float = 1e-4,
        maxiter:     int = 1000,
        n_devices: int | None = None,
    ):
        self.n = n
        self.galerkin_op = galerkin_op
        self.control = control if control is not None else _ZERO_CONTROL
        self.toler_lin = toler_lin
        self.maxiter = maxiter
        self.n_devices = n_devices

    def solve(
        self,
        K_field:   StiffnessField | jnp.ndarray,
        grad_bar:  jnp.ndarray,
        flux_goal: jnp.ndarray | None = None,
    ) -> EllipticSolution:
        eps, sigma, delta, eps_bar_out, status = solve_fourier_galerkin(
            self.n, K_field, self.galerkin_op, grad_bar,
            self.control, flux_goal, self.toler_lin, self.maxiter,
            n_devices=self.n_devices,
        )
        return EllipticSolution(eps, sigma, delta, eps_bar_out, status)
