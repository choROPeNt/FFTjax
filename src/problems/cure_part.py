"""
Part-scale cure: heat conduction with reaction heat through the thickness of
a flat laminate in a closed mould,

    rho c (dT/dt) = d/dz (k dT/dz) + V_m rho_m H_tot dalpha/dt,   T(0) = T(h) = T_mould(t),

coupled to the cure kinetics at every node. Its temperature and cure history
at a chosen depth drives the RVE residual-stress solve (problems.cure), so the
exotherm of a thick part reaches the micro scale. SI units, T in degC.

The through-thickness conductivity is homogenized on the RVE itself
(``transverse_conductivity_table``), for fibers in the laminate plane.
"""

import utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

from typing import NamedTuple, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from materialmodels.cure.kinetics import StruzzieroKinetics
from materialmodels.cure.thermal import ResinThermal
from materialmodels.thermal.isotropic import ThermalConductivityIsotropic
from materialmodels.thermal.transverse_isotropic import ThermalConductivityTransverseIsotropic
from problems.thermal import effective_conductivity


class PartHistory(NamedTuple):
    """Through-thickness history: t (nt,) [s], z (nz,) [m], T and alpha (nt, nz), T_mould (nt,)."""

    t:       np.ndarray
    z:       np.ndarray
    T:       np.ndarray
    alpha:   np.ndarray
    T_mould: np.ndarray

    def at(self, depth: float) -> tuple[np.ndarray, np.ndarray]:
        """T and alpha histories at the node nearest ``depth`` (fraction of the thickness)."""
        i = int(round(depth * (len(self.z) - 1)))
        return self.T[:, i], self.alpha[:, i]


def transverse_conductivity_table(
    n: Tuple[int, ...], L: Tuple[float, ...], phase: jnp.ndarray,
    k_fiber_L: float, k_fiber_T: float, k_matrix: Sequence[float],
    fiber_dir=(0.0, 0.0, 1.0), toler_lin: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Effective conductivity across the fibers (mean of K_xx, K_yy) of the RVE
    for each matrix conductivity in ``k_matrix``: ``(k_matrix, k_eff)``.
    """
    k_eff = []
    fiber = ThermalConductivityTransverseIsotropic(k_fiber_L, k_fiber_T, fiber_dir=fiber_dir)
    for k_m in k_matrix:
        K = effective_conductivity(n, L, phase, [ThermalConductivityIsotropic(float(k_m)), fiber],
                                   toler_lin=toler_lin)
        k_eff.append(0.5 * (K[0, 0] + K[1, 1]))
    return np.asarray(k_matrix, float), np.asarray(k_eff)


def solve_through_thickness(
    kinetics:    StruzzieroKinetics,
    resin:       ResinThermal,
    fiber:       dict,
    Vf:          float,
    k_table:     tuple[np.ndarray, np.ndarray],
    thickness:   float,
    t_mould:     Sequence[float],
    T_mould:     Sequence[float],
    T_start:     float,
    alpha_start: float = 0.0,
    n_z:         int = 41,
    dt:          float = 2.0,
) -> PartHistory:
    """
    Backward-Euler conduction (tridiagonal, conductivity and heat capacity
    lagged one step) with the cure advanced first by Heun's method at the old
    temperature; its heat release is that step's source.

    Parameters
    ----------
    kinetics, resin : cure kinetics and resin thermal model
    fiber        : ``{density, cp, k_L, k_T}`` (materialmodels.cure.card.build_cure_thermal)
    Vf           : fiber volume fraction
    k_table      : ``(k_matrix, k_eff)`` from ``transverse_conductivity_table``
    thickness    : laminate thickness [m]
    t_mould, T_mould : mould temperature knots [s], [degC] (linear in between)
    T_start, alpha_start : uniform initial state
    n_z          : nodes through the thickness (both faces included)
    dt           : time step [s]
    """
    t_knots = np.concatenate([[0.0], np.asarray(t_mould, float)])
    T_knots = np.concatenate([[float(T_start)], np.asarray(T_mould, float)])
    n_t = int(np.ceil(t_knots[-1] / dt))
    t = np.linspace(0.0, t_knots[-1], n_t + 1)
    Tm = np.interp(t, t_knots, T_knots)

    z = np.linspace(0.0, thickness, n_z)
    dz2 = (z[1] - z[0]) ** 2
    Vm = 1.0 - Vf
    rho_c_fiber = Vf * fiber["density"] * fiber["cp"]
    q_total = Vm * resin.heat_of_reaction()
    k_m_tab, k_eff_tab = (jnp.asarray(a) for a in k_table)
    interior = jnp.zeros(n_z, bool).at[1:-1].set(True)

    def step(carry, x):
        T, a = carry
        T_wall, h = x
        r1 = kinetics.rate(a, T)
        r2 = kinetics.rate(jnp.clip(a + h * r1, 0.0, 1.0), T)
        a_new = jnp.clip(a + 0.5 * h * (r1 + r2), 0.0, 1.0)
        q = q_total * (a_new - a) / h

        rho_c = rho_c_fiber + Vm * resin.density * resin.specific_heat(a_new, T)
        k = jnp.interp(resin.conductivity(a_new, T), k_m_tab, k_eff_tab)
        k_face = 0.5 * (k[1:] + k[:-1])                    # k_{i+1/2}, (n_z - 1,)
        c = h / (rho_c * dz2)
        lower = jnp.concatenate([jnp.zeros(1), -c[1:] * k_face])           # coefficient of T_{i-1}
        upper = jnp.concatenate([-c[:-1] * k_face, jnp.zeros(1)])          # coefficient of T_{i+1}
        diag = 1.0 - lower - upper
        rhs = T + h * q / rho_c
        # Dirichlet faces: identity rows
        lower = jnp.where(interior, lower, 0.0)
        upper = jnp.where(interior, upper, 0.0)
        diag = jnp.where(interior, diag, 1.0)
        rhs = jnp.where(interior, rhs, T_wall)
        T_new = jax.lax.linalg.tridiagonal_solve(lower, diag, upper, rhs[:, None])[:, 0]
        return (T_new, a_new), (T_new, a_new)

    T0 = jnp.full(n_z, float(T_start))
    a0 = jnp.full(n_z, float(alpha_start))
    xs = (jnp.asarray(Tm[1:]), jnp.asarray(np.diff(t)))
    _, (T_hist, a_hist) = jax.jit(lambda c, x: jax.lax.scan(step, c, x))((T0, a0), xs)
    T_all = np.vstack([np.asarray(T0)[None], np.asarray(T_hist)])
    a_all = np.vstack([np.asarray(a0)[None], np.asarray(a_hist)])
    return PartHistory(t, z, T_all, a_all, Tm)


def resample_history(t: np.ndarray, T: np.ndarray, alpha: np.ndarray, dt_max: float,
                     max_dT: float, max_dalpha: float = 0.02) -> np.ndarray:
    """
    Indices (> 0, last included) of a fine history for the RVE steps: a new
    step whenever dt, |dT| or |dalpha| since the last one would exceed its cap.
    """
    idx, last = [], 0
    for i in range(1, len(t)):
        if (t[i] - t[last] > dt_max or abs(T[i] - T[last]) > max_dT
                or abs(alpha[i] - alpha[last]) > max_dalpha):
            j = max(i - 1, last + 1)
            idx.append(j)
            last = j
    if not idx or idx[-1] != len(t) - 1:
        idx.append(len(t) - 1)
    return np.asarray(idx)
