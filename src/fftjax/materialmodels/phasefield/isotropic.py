"""
Isotropic AT2 phase-field material: stress and tangent by autodiff of one energy

    psi(eps, d) = g(d) psi_pos(eps) + psi_neg(eps)

so the compressive part is never degraded. Degrading the whole stiffness by
g(d) (degrade_stiffness_field) would degrade it too.
"""

import jax
import jax.numpy as jnp

from fftjax.materialmodels.base import StatefulMechanicalModel
from fftjax.materialmodels.elastic.isotropic import LinearElasticIsotropic
from fftjax.materialmodels.phasefield.degradation import degradation_at2
from fftjax.materialmodels.phasefield.splits import get_split


class PhaseFieldIsotropic(LinearElasticIsotropic, StatefulMechanicalModel):
    """
    LinearElasticIsotropic with an energy split and AT2 degradation; ``Gc`` is required.

    ``split``: ``"amor"`` (volumetric-deviatoric) or ``"miehe"`` (spectral), see
    materialmodels.phasefield.splits. The damage ``d`` is passed in by the
    caller on every call; no state is stored.
    """

    def __init__(self, E: float, nu: float, Gc: float, name: str = "", k_res: float = 1e-6,
                 split: str = "amor"):
        super().__init__(E, nu, name=name, k_res=k_res, Gc=Gc)
        self._split_fn = get_split(split)
        self.split = split

    def psi_split(self, eps: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Undegraded ``(psi_pos, psi_neg)`` of one voxel."""
        return self._split_fn(eps, self.lam, self.mu)

    def psi(self, eps: jnp.ndarray, d: jnp.ndarray) -> jnp.ndarray:
        """Degraded energy density of one voxel."""
        psi_pos, psi_neg = self.psi_split(eps)
        return degradation_at2(d, k=self.k_res) * psi_pos + psi_neg

    damageable = True

    def stress(self, eps: jnp.ndarray, state: tuple = (), d: jnp.ndarray | None = None) -> tuple[jnp.ndarray, tuple]:
        """
        One voxel: ``sigma = dpsi/deps`` (jax.grad) at damage ``d``. No history:
        ``state`` is ``()`` in and out. The driving force is ``psi_split(eps)[0]``.
        """
        self._check_damage(d)
        assert d is not None
        eps = 0.5 * (eps + eps.T)
        return jax.grad(lambda e: self.psi(e, d))(eps), ()

    def __repr__(self) -> str:
        tag = f" ({self.name})" if self.name else ""
        return (f"PhaseFieldIsotropic{tag}: E={self.E:.3g}, nu={self.nu:.3g}, "
                f"Gc={self.Gc:.3g}, k_res={self.k_res:.3g}, split={self.split}")
