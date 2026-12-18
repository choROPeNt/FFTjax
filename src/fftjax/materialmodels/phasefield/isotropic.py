"""
Isotropic AT2 phase-field material: stress and tangent by autodiff of one energy

    psi(eps, d) = g(d) psi_pos(eps) + psi_neg(eps)

so the compressive part is never degraded. Degrading the whole stiffness by
g(d) (degrade_stiffness_field) would degrade it too.
"""

import jax
import jax.numpy as jnp

from fftjax.materialmodels.elastic.isotropic import LinearElasticIsotropic
from fftjax.materialmodels.phasefield.degradation import degradation_at2
from fftjax.materialmodels.phasefield.splits import get_split
from fftjax.materialmodels.tensors import mandel_to_tensor4, stress_and_mandel_tangent


class PhaseFieldIsotropic(LinearElasticIsotropic):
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

    def stress_and_tangent(
        self, eps: jnp.ndarray, d: jnp.ndarray,
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """
        One voxel: ``sigma = dpsi/deps`` (grad) and ``C_tan = dsigma/deps`` (jacfwd).

        Returns
        -------
        sigma   : (3, 3)
        C_tan   : (3, 3, 3, 3)
        psi_pos : scalar driving force, for update_history_hybrid
        """
        sigma, C6, psi_pos = self.stress_and_tangent_mandel(eps, d)
        return sigma, mandel_to_tensor4(C6), psi_pos

    def stress_and_tangent_mandel(self, eps: jnp.ndarray, d: jnp.ndarray):
        """``stress_and_tangent`` with the tangent as a (6, 6) Mandel matrix."""
        def _psi_fn(e):
            psi_pos, psi_neg = self.psi_split(e)
            return degradation_at2(d, k=self.k_res) * psi_pos + psi_neg, psi_pos

        return stress_and_mandel_tangent(lambda e: jax.grad(_psi_fn, has_aux=True)(e), eps)

    def stress(self, eps: jnp.ndarray, d: jnp.ndarray) -> jnp.ndarray:
        """``sigma`` of one voxel."""
        sigma, _, _ = self.stress_and_tangent(eps, d)
        return sigma

    def stiffness_tensor(self, eps: jnp.ndarray, d: jnp.ndarray) -> jnp.ndarray:
        """(3, 3, 3, 3) degraded tangent of one voxel."""
        _, C_tan, _ = self.stress_and_tangent(eps, d)
        return C_tan

    def stress_and_tangent_field(
        self, eps_field: jnp.ndarray, d_field: jnp.ndarray,
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """
        ``stress_and_tangent`` per voxel.

        Parameters
        ----------
        eps_field : (3, 3, Nv)
        d_field   : (Nv,)

        Returns
        -------
        sigma_field   : (3, 3, Nv)
        C6_field      : (6, 6, Nv) Mandel tangent
        psi_pos_field : (Nv,)
        """
        eps_vox = eps_field.transpose(2, 0, 1)
        sigma_vox, C_vox, psi_pos_field = jax.vmap(self.stress_and_tangent_mandel)(eps_vox, d_field)
        sigma_field = sigma_vox.transpose(1, 2, 0)
        C_field     = C_vox.transpose(1, 2, 0)
        return sigma_field, C_field, psi_pos_field

    def __repr__(self) -> str:
        tag = f" ({self.name})" if self.name else ""
        return (f"PhaseFieldIsotropic{tag}: E={self.E:.3g}, nu={self.nu:.3g}, "
                f"Gc={self.Gc:.3g}, k_res={self.k_res:.3g}, split={self.split}")
