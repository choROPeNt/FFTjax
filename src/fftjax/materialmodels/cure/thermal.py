"""
Cure-dependent thermal properties of the resin (Struzziero et al. 2019):
specific heat (Eq. 17) and conductivity (Eq. 19). SI units, T in degC.
"""

import jax.numpy as jnp

from fftjax.materialmodels.cure.kinetics import KELVIN, DiBenedetto


class ResinThermal:
    """
    c_p = C_r + C_ra alpha + C_rT T
          + (C_g + C_gT T - C_r - C_ra alpha - C_rT T) / (1 + exp(C_w (T - Tg - sigma - sigma_T T)))
    K   = (1 + theta alpha) / (beta + gamma T_K)

    Parameters as the card's ``matrix.thermal`` block (c_p in J/(g K));
    ``density`` [kg/m3], ``H_tot`` [J/g] total heat of reaction,
    ``K_T_range`` [degC] the temperatures Eq. 19 is evaluated within.
    """

    def __init__(self, tg: DiBenedetto, density, H_tot, Crub, CrubT, Crub_a, Cglass, CglassT,
                 Cw, sigma, sigmaT, theta, beta, gamma, K_T_range=(130.0, 180.0)):
        self.tg = tg
        self.K_T_range = tuple(float(v) for v in K_T_range)
        self.density, self.H_tot = float(density), float(H_tot)
        self.Crub, self.CrubT, self.Crub_a = float(Crub), float(CrubT), float(Crub_a)
        self.Cglass, self.CglassT = float(Cglass), float(CglassT)
        self.Cw, self.sigma, self.sigmaT = float(Cw), float(sigma), float(sigmaT)
        self.theta, self.beta, self.gamma = float(theta), float(beta), float(gamma)

    def specific_heat(self, alpha, T):
        """c_p [J/(kg K)]."""
        rub = self.Crub + self.Crub_a * alpha + self.CrubT * T
        glass = self.Cglass + self.CglassT * T
        x = self.Cw * (T - self.tg(alpha) - self.sigma - self.sigmaT * T)
        # 1 / (1 + exp(x)) written as sigmoid(-x): no overflow deep in the rubber
        return 1e3 * (rub + (glass - rub) * jnp.exp(-jnp.logaddexp(0.0, x)))

    def conductivity(self, alpha, T):
        """K [W/(m K)], with T clamped to ``K_T_range``."""
        # Eq. 19 was fitted on 137 and 156 degC isotherms; its denominator
        # vanishes at 80.5 degC (RTM6), giving K -> inf, then K < 0 below.
        T_fit = jnp.clip(T, *self.K_T_range)
        return (1.0 + self.theta * alpha) / (self.beta + self.gamma * (T_fit + KELVIN))

    def heat_of_reaction(self) -> float:
        """Total heat of reaction per resin volume [J/m3]."""
        return self.density * self.H_tot * 1e3

    def __repr__(self) -> str:
        return (f"ResinThermal(rho={self.density:g}, H_tot={self.H_tot:g} J/g, c_p Eq.17, "
                f"K Eq.19: theta={self.theta:g}, beta={self.beta:g}, gamma={self.gamma:g})")
