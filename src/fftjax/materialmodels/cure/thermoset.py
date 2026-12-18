"""
Curing thermoset matrix and thermoelastic fiber for incremental
residual-stress analysis: stiffness and the thermochemical eigenstrain
increment of a cure/temperature step. Units: MPa, 1/K, degC.
"""

import jax.numpy as jnp
import numpy as np

from fftjax.materialmodels.base import MechanicalModel
from fftjax.materialmodels.cure.kinetics import DiBenedetto, StruzzieroKinetics
from fftjax.materialmodels.elastic.isotropic import LinearElasticIsotropic
from fftjax.materialmodels.elastic.transverse_isotropic import TransverseIsotropic
from fftjax.materialmodels.tensors import transverse_isotropic_tensor2


class CuringThermoset(MechanicalModel):
    """
    Cure-hardening instantaneously linear elastic (CHILE) matrix, isotropic
    with constant nu. In T* = Tg(alpha) - T the modulus is E_rubbery below
    Tc1, E_glassy above Tc2 and linear in between; the same weight w(T*)
    blends the rubbery and glassy CTE. Below ``alpha_gel`` the resin is
    liquid and carries no eigenstrain.

    Parameters
    ----------
    kinetics            : StruzzieroKinetics (carries the DiBenedetto ``tg``)
    E_glassy, E_rubbery : CHILE moduli
    nu                  : Poisson's ratio
    Tc1, Tc2            : CHILE window in T* [K]
    alpha_gel           : gel point
    cte_glassy_T, cte_glassy : glassy linear CTE table, interpolated in T
                          (clamped); a scalar cte_glassy needs no table
    cte_rubbery         : rubbery linear CTE
    shrinkage_vol       : total volumetric chemical shrinkage over alpha 0..1
    """

    def __init__(self, kinetics: StruzzieroKinetics, E_glassy, E_rubbery, nu, Tc1, Tc2,
                 alpha_gel, cte_glassy, cte_rubbery, shrinkage_vol, cte_glassy_T=None,
                 name: str = "matrix"):
        self.kinetics = kinetics
        self.E_glassy, self.E_rubbery, self.nu = float(E_glassy), float(E_rubbery), float(nu)
        self.Tc1, self.Tc2, self.alpha_gel = float(Tc1), float(Tc2), float(alpha_gel)
        self.cte_glassy_T = None if cte_glassy_T is None else np.asarray(cte_glassy_T, float)
        self.cte_glassy = np.asarray(cte_glassy, float)
        self.cte_rubbery, self.shrinkage_vol = float(cte_rubbery), float(shrinkage_vol)
        self.name = name

    @property
    def tg(self) -> DiBenedetto:
        return self.kinetics.tg

    def glassy_weight(self, alpha, T):
        """CHILE weight in [0, 1]: 0 rubbery, 1 glassy."""
        T_star = self.tg(alpha) - T
        return jnp.clip((T_star - self.Tc1) / (self.Tc2 - self.Tc1), 0.0, 1.0)

    def modulus(self, alpha, T) -> jnp.ndarray:
        """Young's modulus at (alpha, T)."""
        w = self.glassy_weight(alpha, T)
        return self.E_rubbery + w * (self.E_glassy - self.E_rubbery)

    def cte(self, alpha, T):
        """Linear CTE at (alpha, T)."""
        if self.cte_glassy_T is None:
            cte_g = float(self.cte_glassy)
        else:
            cte_g = jnp.interp(T, self.cte_glassy_T, self.cte_glassy)
        w = self.glassy_weight(alpha, T)
        return self.cte_rubbery + w * (cte_g - self.cte_rubbery)

    def elastic_stiffness_tensor(self) -> jnp.ndarray:
        """Fully cured glassy stiffness (a reference medium)."""
        return LinearElasticIsotropic(self.E_glassy, self.nu).elastic_stiffness_tensor()

    def unit_stiffness_tensor(self) -> jnp.ndarray:
        """(3, 3, 3, 3) stiffness per unit Young's modulus; C = E(alpha, T) times this."""
        return LinearElasticIsotropic(1.0, self.nu).elastic_stiffness_tensor()

    def post_gel_fraction(self, alpha0, alpha1):
        """Fraction of a step (alpha0 -> alpha1) past gelation, linear in alpha; elementwise."""
        ag = self.alpha_gel
        crossing: jnp.ndarray = (alpha1 - ag) / jnp.where(alpha1 > alpha0, alpha1 - alpha0, 1.0)
        return jnp.where(alpha1 <= ag, 0.0, jnp.where(alpha0 >= ag, 1.0, crossing))

    def eigenstrain_increment(self, alpha0, alpha1, T0, T1) -> jnp.ndarray:
        """
        Isotropic linear eigenstrain increment of a step (alpha0, T0) ->
        (alpha1, T1), counted only past gelation: thermal CTE dT at the
        step midpoint plus chemical -shrinkage_vol/3 dalpha. A step that
        crosses the gel point counts its post-gel fraction (in alpha).
        Elementwise.
        """
        frac = self.post_gel_fraction(alpha0, alpha1)
        d_thermal = self.cte(0.5 * (alpha0 + alpha1), 0.5 * (T0 + T1)) * (T1 - T0) * frac
        d_chemical = -self.shrinkage_vol / 3.0 * jnp.maximum(alpha1 - jnp.maximum(alpha0, self.alpha_gel), 0.0)
        return d_thermal + d_chemical

    def __repr__(self) -> str:
        return (f"CuringThermoset ({self.name}): E_glassy={self.E_glassy:g}, "
                f"E_rubbery={self.E_rubbery:g}, nu={self.nu:g}, CHILE Tc1={self.Tc1:g}, "
                f"Tc2={self.Tc2:g}, alpha_gel={self.alpha_gel:g}, "
                f"shrinkage_vol={self.shrinkage_vol:g}, {self.tg}")


class ThermoelasticFiber(MechanicalModel):
    """
    Transversely isotropic elastic fiber with axial/transverse CTE.

    Parameters
    ----------
    elastic      : TransverseIsotropic (carries ``fiber_dir``)
    cte_L, cte_T : linear CTE along and across the fiber
    """

    def __init__(self, elastic: TransverseIsotropic, cte_L: float, cte_T: float):
        self.elastic = elastic
        self.cte_L, self.cte_T = float(cte_L), float(cte_T)
        self.name = elastic.name

    def elastic_stiffness_tensor(self) -> jnp.ndarray:
        return self.elastic.elastic_stiffness_tensor()

    def expansion_tensor(self) -> jnp.ndarray:
        """(3, 3) CTE tensor, or (3, 3, Nv) for a per-voxel ``fiber_dir``."""
        return transverse_isotropic_tensor2(self.cte_L, self.cte_T, self.elastic.fiber_dir)

    def __repr__(self) -> str:
        return f"ThermoelasticFiber: {self.elastic!r}, cte_L={self.cte_L:g}, cte_T={self.cte_T:g}"
