"""
Thermoset cure kinetics: degree of cure alpha(t) under a temperature history,
and the DiBenedetto glass transition Tg(alpha). Temperatures in degC at the
interface, Kelvin inside the Arrhenius terms.
"""

import jax.numpy as jnp

R_GAS = 8.314462618    # J/(mol K)
KELVIN = 273.15


class DiBenedetto:
    """``(Tg - Tg0) / (Tg_inf - Tg0) = lam alpha / (1 - (1 - lam) alpha)``."""

    def __init__(self, Tg0: float, Tg_inf: float, lam: float):
        self.Tg0, self.Tg_inf, self.lam = float(Tg0), float(Tg_inf), float(lam)

    def __call__(self, alpha):
        """Tg [degC] at degree of cure alpha."""
        x = self.lam * alpha / (1.0 - (1.0 - self.lam) * alpha)
        return self.Tg0 + (self.Tg_inf - self.Tg0) * x

    def __repr__(self) -> str:
        return f"DiBenedetto(Tg0={self.Tg0:g}, Tg_inf={self.Tg_inf:g}, lam={self.lam:g})"


class StruzzieroKinetics:
    """
    Two-path autocatalytic kinetics with explicit diffusion control
    (Struzziero et al. 2019, Eq. 10-13):

        dalpha/dt = k1 (1 - alpha)^n1 + k2 alpha^m (1 - alpha)^n2
        1/k_i     = 1/(A_i exp(-E_i/RT)) + 1/k_D
        k_D       = A_D exp(-E_D/RT) exp(-b / (f (T - Tg(alpha)) + g))
    """

    def __init__(self, A1, A2, E1, E2, n1, n2, m, AD, ED, b, f, g, tg: DiBenedetto):
        self.A1, self.A2, self.E1, self.E2 = float(A1), float(A2), float(E1), float(E2)
        self.n1, self.n2, self.m = float(n1), float(n2), float(m)
        self.AD, self.ED, self.b, self.f, self.g = float(AD), float(ED), float(b), float(f), float(g)
        self.tg = tg

    def rate(self, alpha, T):
        """dalpha/dt [1/s] at alpha and T [degC]."""
        TK = T + KELVIN
        # The free-volume fraction f (T - Tg) + g reaches 0 at Tg - g/f
        # (~52 K below Tg); clamped there, k_D -> 0 freezes the cure (glassy).
        fv = jnp.maximum(self.f * (T - self.tg(alpha)) + self.g, 1e-6)
        kD = self.AD * jnp.exp(-self.ED / (R_GAS * TK)) * jnp.exp(-self.b / fv)
        k1c = self.A1 * jnp.exp(-self.E1 / (R_GAS * TK))
        k2c = self.A2 * jnp.exp(-self.E2 / (R_GAS * TK))
        k1 = 1.0 / (1.0 / k1c + 1.0 / kD)
        k2 = 1.0 / (1.0 / k2c + 1.0 / kD)
        a = jnp.clip(alpha, 0.0, 1.0)
        return k1 * (1.0 - a) ** self.n1 + k2 * a ** self.m * (1.0 - a) ** self.n2

    def advance(self, alpha, T0: float, T1: float, dt: float, max_substep: float = 10.0) -> jnp.ndarray:
        """
        alpha after ``dt`` seconds with T linear from T0 to T1 (classical RK4,
        substeps <= ``max_substep`` s), clipped to [0, 1].
        """
        n_sub = max(1, int(jnp.ceil(dt / max_substep)))
        h = dt / n_sub

        def T_at(s):
            return T0 + (T1 - T0) * s / dt if dt > 0 else T1

        a = jnp.asarray(alpha, dtype=float)
        for i in range(n_sub):
            s = i * h
            k1 = self.rate(a, T_at(s))
            k2 = self.rate(a + 0.5 * h * k1, T_at(s + 0.5 * h))
            k3 = self.rate(a + 0.5 * h * k2, T_at(s + 0.5 * h))
            k4 = self.rate(a + h * k3, T_at(s + h))
            a = jnp.clip(a + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4), 0.0, 1.0)
        return a

    def __repr__(self) -> str:
        return (f"StruzzieroKinetics(A1={self.A1:.4g}, E1={self.E1:.6g}, A2={self.A2:.4g}, "
                f"E2={self.E2:.6g}, n1={self.n1:g}, n2={self.n2:g}, m={self.m:g}, "
                f"AD={self.AD:.3g}, ED={self.ED:.6g}, b={self.b:g}, f={self.f:g}, g={self.g:g})")
