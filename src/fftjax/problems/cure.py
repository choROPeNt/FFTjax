"""
Process-induced residual stress of a curing fiber composite RVE: cure
kinetics along a prescribed macroscopic temperature history, then
incremental thermochemical eigenstrain mechanics

    div sigma = 0,   sigma_{n+1} = sigma_n + C(alpha, T) : (deps - deps*)

with traction-free macroscopic boundary conditions (all stress-controlled,
target 0) by default. Each step is one Newton solve of a linear law.
Optionally (``RVEHeat``) the temperature is a field: the prescribed history
is its mean (the macroscopic boundary condition) and the cure heat of each
matrix voxel drives a periodic fluctuation, so cure, Tg, stiffness and
eigenstrain all vary per voxel.
Phases: 0 = matrix (CuringThermoset), 1 = fiber (ThermoelasticFiber).
"""

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

import math
from typing import Any, NamedTuple, Sequence, Tuple

import jax.numpy as jnp
import numpy as np

from fftjax.materialmodels.cure.thermoset import CuringThermoset, ThermoelasticFiber
from fftjax.materialmodels.stiffness import PhaseStiffness, as_stiffness
from fftjax.materialmodels.tensors import check_spin_invariant, tensor4_to_mandel, transverse_isotropic_tensor2
from fftjax.operators.green import build_freq_grid
from fftjax.post.fields import field_to_grid, macroscopic_response, mechanical_fields, to_voigt, von_mises
from fftjax.problems.utils.incremental import IncrementResult, Observer, solve_path
from fftjax.solvers.elliptic.vector.displacement_based_nonlinear import build_newton_kernels, solve_displacement_based_nonlinear
from fftjax.solvers.parabolic.scalar import solve_backward_euler_step
from fftjax.solvers.types import SolveStatus

TRACTION_FREE = ((1, 1, 1), (1, 1, 1), (1, 1, 1))


def cure_cycle(T_start: float, segments: Sequence[dict], dt: float = 5.0,
               max_dT: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """
    Step-end times [s] and temperatures [degC] of a piecewise-linear cycle.

    ``segments``: ``{ramp_to: T, rate: K/min}`` or ``{hold: min}``, each with
    an optional step size ``dt`` [min] overriding the default ``dt``;
    ``max_dT`` [K] additionally caps the temperature change per step.
    """
    t, T = 0.0, float(T_start)
    times, temps = [], []
    for seg in segments:
        if "ramp_to" in seg:
            T_end = float(seg["ramp_to"])
            duration = abs(T_end - T) / float(seg["rate"]) * 60.0
        elif "hold" in seg:
            T_end, duration = T, float(seg["hold"]) * 60.0
        else:
            raise ValueError(f"segment needs 'ramp_to' + 'rate' or 'hold', got {seg!r}")
        n_steps = max(1, math.ceil(duration / (float(seg.get("dt", dt)) * 60.0)))
        if max_dT is not None:
            n_steps = max(n_steps, math.ceil(abs(T_end - T) / max_dT))
        for k in range(1, n_steps + 1):
            times.append(t + duration * k / n_steps)
            temps.append(T + (T_end - T) * k / n_steps)
        t, T = t + duration, T_end
    return np.asarray(times), np.asarray(temps)


class CureIncrement(NamedTuple):
    """
    One step of the cure/cool-down history.

    eps, sigma : (3, 3, Nv) total strain and residual stress
    eps_star   : (3, 3, Nv) accumulated thermochemical eigenstrain
    phase      : (Nv,) phase index (0 = matrix)
    alpha, T, Tg, E : (Nv,) degree of cure, temperature [degC], glass
                 transition and matrix modulus; alpha, Tg, E are meaningful
                 in the matrix only
    status     : Newton status (0 iterations before gelation: no solve)
    heat       : status of the RVE heat solve (None without one)
    """

    eps:      jnp.ndarray
    sigma:    jnp.ndarray
    eps_star: jnp.ndarray
    phase:    jnp.ndarray
    alpha:    jnp.ndarray
    T:        jnp.ndarray
    Tg:       jnp.ndarray
    E:        jnp.ndarray
    status:   SolveStatus
    heat:     SolveStatus | None = None

    @property
    def converged(self):
        if self.heat is None:
            return self.status.converged
        return self.status.converged & self.heat.converged

    def statuses(self) -> dict[str, SolveStatus]:
        return {"newton": self.status} | ({} if self.heat is None else {"heat": self.heat})

    def macroscopic(self) -> dict[str, Any]:
        """Cure state (matrix means, temperature spread), homogenized response
        (eps_bar = free thermochemical strain of the RVE) and matrix stress measures."""
        matrix = np.asarray(self.phase) == 0
        sig = np.asarray(self.sigma)[:, :, matrix]
        hydro = np.trace(sig, axis1=0, axis2=1) / 3.0
        vm = von_mises(np.moveaxis(sig, -1, 0))
        T, a = np.asarray(self.T), np.asarray(self.alpha)[matrix]
        out: dict[str, Any] = {"T": float(T.mean()), "T_spread": float(T.max() - T.min()),
               "alpha": float(a.mean()), "alpha_spread": float(a.max() - a.min()),
               "Tg": float(np.asarray(self.Tg)[matrix].mean()),
               "E_matrix": float(np.asarray(self.E)[matrix].mean())}
        out.update(macroscopic_response(jnp.mean(self.eps, axis=-1), jnp.mean(self.sigma, axis=-1)))
        out.update({
            "matrix_mises_mean": float(vm.mean()) if vm.size else 0.0,
            "matrix_mises_max":  float(vm.max()) if vm.size else 0.0,
            "matrix_hydro_min":  float(hydro.min()) if hydro.size else 0.0,
            "matrix_hydro_max":  float(hydro.max()) if hydro.size else 0.0,
        })
        return out

    def fields(self, n: Tuple[int, ...], L: Tuple[float, ...]) -> dict[str, np.ndarray]:
        """``mechanical_fields`` plus the eigenstrain, the hydrostatic stress,
        the temperature, and the matrix degree of cure (0 in the fibers),
        glass transition temperature and modulus (NaN in the fibers)."""
        fields = mechanical_fields(self.eps, self.sigma, jnp.mean(self.eps, axis=-1), n, L)
        fields["eigenstrain"] = to_voigt(field_to_grid(self.eps_star, n)).astype(np.float64)
        sigma_grid = field_to_grid(self.sigma, n)
        fields["hydrostatic_stress"] = (np.trace(sigma_grid, axis1=-2, axis2=-1) / 3.0).astype(np.float64)
        matrix = (np.asarray(self.phase) == 0).reshape(n)
        fields["degree_of_cure"] = np.where(matrix, np.asarray(self.alpha).reshape(n), 0.0)
        fields["glass_transition_temperature"] = np.where(matrix, np.asarray(self.Tg).reshape(n), np.nan)
        fields["matrix_modulus"] = np.where(matrix, np.asarray(self.E).reshape(n), np.nan)
        fields["temperature"] = np.asarray(self.T, dtype=np.float64).reshape(n)
        return fields


def _incremental_elastic(eps, state, C_field, deps_star):
    """sigma = sigma_n + C : (eps - eps_n - deps*); tangent C; state (eps_n, sigma_n)."""
    eps_n, sigma_n = state
    C = as_stiffness(C_field)
    sigma = sigma_n + C.apply(eps - eps_n - deps_star)
    return sigma, C, (eps, sigma)


class RVEHeat:
    """
    Heat conduction with cure heat on the RVE under a prescribed macroscopic
    temperature: T = T_bar(t) + theta(x), theta periodic with zero
    capacity-weighted mean,

        c dtheta/dt = div(k grad theta) + s - c dT_bar/dt + Q(t),

    s = rho_m H_tot dalpha/dt in the matrix and Q the uniform exchange with
    the surrounding part that keeps <c theta> = 0. SI units (L in m).
    """

    def __init__(self, n, L_m, phase, resin, fiber: dict, fiber_dir, toler_lin=1e-10, maxiter_lin=1000,
                 n_devices: int | None = None):
        self.n, self.phase = n, jnp.asarray(phase)
        self.resin, self.fiber = resin, fiber
        self.xi = build_freq_grid(n, L_m)
        Nv = math.prod(n)
        self.K_fiber = jnp.broadcast_to(
            transverse_isotropic_tensor2(fiber["k_L"], fiber["k_T"], fiber_dir).reshape(3, 3, -1), (3, 3, Nv))
        self.toler_lin, self.maxiter, self.n_devices = toler_lin, maxiter_lin, n_devices

    def step(self, theta0, alpha0, alpha1, T_bar0, T_bar1, dt):
        """theta at the step end, and the heat-solve status."""
        is_fiber = self.phase > 0
        T0 = T_bar0 + theta0
        c = jnp.where(is_fiber, self.fiber["density"] * self.fiber["cp"],
                      self.resin.density * self.resin.specific_heat(alpha1, T0))
        k_m = self.resin.conductivity(alpha1, T0)
        K = jnp.where(is_fiber[None, None, :], self.K_fiber, k_m * jnp.eye(3)[:, :, None])
        s = jnp.where(is_fiber, 0.0, self.resin.heat_of_reaction() * (alpha1 - alpha0) / dt)
        src = s - c * (T_bar1 - T_bar0) / dt
        Q = -jnp.mean(c * theta0 / dt + src)
        theta, *_, status = solve_backward_euler_step(
            self.n, K, c, self.xi, jnp.zeros(3), theta0, dt, src + Q,
            toler_lin=self.toler_lin, maxiter_lin=self.maxiter, n_devices=self.n_devices)
        return theta, status


def solve_cure(
    n:           Tuple[int, ...],
    L:           Tuple[float, ...],
    phase:       jnp.ndarray,
    matrix:      CuringThermoset,
    fiber:       ThermoelasticFiber,
    times:       Sequence[float] | np.ndarray,
    temps:       Sequence[float] | np.ndarray,
    T_start:     float,
    alpha_start: float = 0.0,
    heat:        RVEHeat | None = None,
    control:     Tuple[Tuple[int, ...], ...] = TRACTION_FREE,
    toler_lin:   float = 1e-8,
    maxiter_lin: int = 2000,
    toler_nr:    float = 1e-6,
    maxiter_nr:  int = 5,
    n_devices:   int | None = None,
    observers:   Sequence[Observer] = (),
) -> list[IncrementResult[CureIncrement]]:
    """
    Cure, heat and cool an RVE along (times, temps), one increment per entry.

    Parameters
    ----------
    n, L        : grid shape and domain size
    phase       : (Nv,) 0 = matrix, 1 = fiber
    matrix, fiber : materialmodels.cure models
    times, temps : step-end times [s] and macroscopic temperatures [degC]
                  (``cure_cycle``)
    T_start, alpha_start : uniform state at t = 0
    heat        : RVEHeat resolves the temperature field with cure heat
                  (temps = its mean); None keeps T uniform = temps
    control     : (3, 3) 0/1 stress-control mask with zero target
                  (default traction-free; zeros = fully constrained)
    toler_lin, maxiter_lin, toler_nr, maxiter_nr : CG and Newton controls
    n_devices   : device cap (None = all)
    observers   : per-increment observers, see problems.utils.incremental

    Returns
    -------
    list[IncrementResult]; ``.t`` the time [s], ``.solution`` a CureIncrement
    """
    phase = jnp.asarray(phase)
    Nv = math.prod(n)
    fiber_mask = phase > 0
    is_fiber = fiber_mask[None, None, :]
    eye = jnp.eye(3)[:, :, None]
    cte_fiber = jnp.broadcast_to(fiber.expansion_tensor().reshape(3, 3, -1), (3, 3, Nv))
    # Matrix C_unit * E(x), fiber constant or rotated per voxel: phase index + scale (+ direction).
    fiber_dir = fiber.elastic.fiber_dir
    per_voxel = jnp.ndim(fiber_dir) > 1
    C_fiber = fiber.elastic.reference_stiffness_tensor() if per_voxel else fiber.elastic_stiffness_tensor()
    if per_voxel:
        check_spin_invariant(C_fiber, "cure fiber reference stiffness")
    C_stack = jnp.stack([tensor4_to_mandel(matrix.unit_stiffness_tensor()), tensor4_to_mandel(C_fiber)])
    direction = jnp.where(fiber_mask, fiber_dir, 0.0) if per_voxel else None
    def cure_stiffness(E: jnp.ndarray) -> PhaseStiffness:
        return PhaseStiffness(C_stack, fiber_mask.astype(jnp.int32), jnp.where(fiber_mask, 1.0, E), direction)
    xi_flat = build_freq_grid(n, L)
    kernels = build_newton_kernels(n, _incremental_elastic, control=control,
                                   maxiter_lin=maxiter_lin, n_devices=n_devices)

    zeros = jnp.zeros((3, 3, Nv))
    s = {"t": 0.0, "T_bar": float(T_start), "theta": jnp.zeros(Nv),
         "alpha": jnp.full(Nv, float(alpha_start)), "eps": zeros, "sigma": zeros, "eps_star": zeros}
    time_of = dict(zip((float(t) for t in times), (float(T) for T in temps)))

    def solve_fn(t: float) -> CureIncrement:
        dt = t - s["t"]
        T_bar0, T_bar1 = s["T_bar"], time_of[t]
        a0, theta0 = s["alpha"], s["theta"]
        T0 = T_bar0 + theta0
        # Cure first, along the old temperature fluctuation; its heat drives theta.
        a1 = jnp.where(fiber_mask, 0.0, matrix.kinetics.advance(a0, T0, T_bar1 + theta0, dt))
        heat_status = None
        if heat is not None:
            theta1, heat_status = heat.step(theta0, a0, a1, T_bar0, T_bar1, dt)
        else:
            theta1 = theta0
        T1 = T_bar1 + theta1
        E = matrix.modulus(a1, T1)

        # Fibers are stress-free while the surrounding resin is liquid: they
        # follow the matrix's mean gelation.
        matrix_vox = ~fiber_mask
        frac_fiber = float(matrix.post_gel_fraction(jnp.mean(a0, where=matrix_vox),
                                                    jnp.mean(a1, where=matrix_vox)))
        de_m = jnp.where(fiber_mask, 0.0, matrix.eigenstrain_increment(a0, a1, T0, T1))
        if frac_fiber == 0.0 and not bool(jnp.any(de_m != 0.0)):   # all liquid: no stress
            eps, sigma, eps_star = s["eps"], s["sigma"], s["eps_star"]
            status = SolveStatus(jnp.array(True), 0, 0.0)
        else:
            deps_star = jnp.where(is_fiber, cte_fiber * (frac_fiber * (T1 - T0))[None, None, :],
                                  de_m[None, None, :] * eye)
            C_field = cure_stiffness(E)
            eps_mean = jnp.mean(s["eps"], axis=-1)
            eps, sigma, _, ok, n_iter, res = solve_displacement_based_nonlinear(
                n, xi_flat, jnp.zeros((3, 3)), _incremental_elastic, (s["eps"], s["sigma"]),
                toler_lin=toler_lin, maxiter_lin=maxiter_lin, toler_nr=toler_nr,
                maxiter_nr=maxiter_nr, delta_init=s["eps"] - eps_mean[:, :, None],
                control=control, eps_bar_free_init=eps_mean * jnp.asarray(control, float),
                n_devices=n_devices, return_residual=True,
                local_args=(C_field, deps_star), kernels=kernels,
            )
            eps_star = s["eps_star"] + deps_star
            status = SolveStatus(jnp.array(ok), n_iter, res)

        s.update(t=t, T_bar=T_bar1, theta=theta1, alpha=a1, eps=eps, sigma=sigma, eps_star=eps_star)
        return CureIncrement(eps, sigma, eps_star, phase, a1, T1, matrix.tg(a1), E, status, heat_status)

    return solve_path(solve_fn, [float(t) for t in times], observers)
