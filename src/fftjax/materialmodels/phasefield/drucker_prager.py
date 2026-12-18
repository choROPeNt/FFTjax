"""
Phase-field fracture of a Drucker-Prager matrix: a pressure-sensitive
elastoplastic material that also cracks (epoxy yields before it fails). The
return mapping is DruckerPrager's, called through super().

Coupling through the effective stress: the return runs undegraded, then

    sigma = g(d) (s_eff + <p_eff>_+ I) + <p_eff>_- I

(Amor at the stress level, AT2 g; compressive pressure is never degraded).
The yield surface never sees d. Degrading the yield stress as well is not
built: it collides with DruckerPrager's static affine tip-rounded
conditioning (see plasticity_drucker_prager._solve_dlam_hyperbolic).

Driving force: H = <psi_e^+(eps - eps_p) + beta_p W_p - psi_c>_+

- psi_e^+ on the ELASTIC strain: plastic strain stores no energy.
- beta_p = 0: brittle crack in a plastic solid; > 0: ductile fracture.
- W_p = sum sigma_eff : d(eps_p), exact for non-associated flow too;
  floored at 0 per increment (see stress()).
- psi_c = sigma_crit^2 / (2E): AT2 has no threshold (homogeneous
  d = 2H/(Gc/l0 + 2H) > 0 for any H), so the curve bends off from the
  origin and a plastic material never reaches yield. Raising Gc is no fix:
  on the PP card at l0 = 0.5, d at yield 0.20 / 0.01 needs Gc 1.6 / 38.7
  N/mm, and at ~39 nothing fractures. Exact for uniaxial tension;
  sigma_crit = sigma_y0/(1 + a_f) starts damage at yield. Non-variational
  (Miehe et al. 2010); AT1 would be the principled alternative. Default None
  is no threshold.

Gotchas:

- The tangent is non-symmetric where a voxel is damaged AND plastic, even
  for associated flow (rel. asymmetry 5e-7 at d = 1e-6, 0.3 at d = 0.9; an
  elastic state stays symmetric): Amor's g P_+ + P_- does not commute with
  the elastoplastic tangent. Do not symmetrize it -- Newton needs it. The
  capped CG this was once blamed for was an indefinite mixed-BC
  preconditioner (fixed; CG iterations equal on the tangent and its
  symmetric part, CODE_REVIEW.md R1, N3).
- Newton cycling past the softening branch (small NEGATIVE stress under
  tension, irreproducible results) came from starting each increment at the
  uniform eps_bar; problems.phasefield_fracture threads ``eps_init`` (the previous
  strain) for it. A caller driving solve_phasefield_fracture directly must too.
- The tangent jumps across p_eff = 0 (g K vs K), as in PhaseFieldIsotropic.
- A fully cracked voxel keeps flowing plastically while transmitting almost
  nothing; eps_p and alpha inside a crack are not meaningful.

State is ``(eps_p, alpha, W_p)``, carried by the caller; d is never stored.
``driving_force_field`` is the duck-type marker of a stateful phase-field
material (materialmodels.assembly.assemble_inelastic_pff_local_update). The
methods deliberately shadow DruckerPrager's with ``d`` added, so a call
written for the undamaged signature raises instead of running undegraded.
"""

import copy
import sys

import jax
import jax.numpy as jnp

from fftjax.materialmodels.inelastic.hardening import OffsetHardening
from fftjax.materialmodels.inelastic.plasticity_drucker_prager import DruckerPrager
from fftjax.materialmodels.phasefield.degradation import degradation_at2
from fftjax.materialmodels.phasefield.splits import amor_split
from fftjax.materialmodels.tensors import mandel_to_tensor4, stress_and_mandel_tangent


class PhaseFieldDruckerPrager(DruckerPrager):
    """
    Drucker-Prager plasticity with AT2 damage on the effective stress.

    Parameters
    ----------
    E, nu      : isotropic elastic constants
    Gc         : critical energy release rate (required)
    sigma_y0, H, hardening, a_f, a_g, a_tip : as DruckerPrager (a_f required)
    beta_p     : weight of plastic work in the driving force, >= 0 (0 = brittle)
    sigma_crit : damage-initiation stress, None = no threshold;
                 ``sigma_y0/(1 + a_f)`` starts damage at yield
    k_res      : AT2 residual stiffness
    plastic_freeze_onset, plastic_freeze_full : damage range over which plastic
                 flow is switched off (both or neither; None keeps it), see
                 ``_freeze_offset``
    name       : label
    """

    def __init__(self, E: float, nu: float, Gc: float,
                 sigma_y0: float | None = None, H: float | None = None,
                 a_f: float | None = None, a_g: float | None = None,
                 a_tip: float = 0.0,
                 hardening=None, beta_p: float = 0.0,
                 sigma_crit: float | None = None,
                 plastic_freeze_onset: float | None = None,
                 plastic_freeze_full: float | None = None,
                 name: str = "", k_res: float = 1e-6):
        super().__init__(E, nu, sigma_y0=sigma_y0, H=H, a_f=a_f, a_g=a_g,
                         a_tip=a_tip, hardening=hardening, name=name,
                         k_res=k_res, Gc=Gc)
        if (plastic_freeze_onset is None) != (plastic_freeze_full is None):
            raise ValueError(
                f"PhaseFieldDruckerPrager {self.name!r}: give both "
                "plastic_freeze_onset and plastic_freeze_full, or neither")
        self.plastic_freeze = None
        if plastic_freeze_onset is not None:
            assert plastic_freeze_full is not None   # both or neither, checked above
            d0, d1 = float(plastic_freeze_onset), float(plastic_freeze_full)
            if not 0.0 <= d0 < d1 <= 1.0:
                raise ValueError(
                    f"PhaseFieldDruckerPrager {self.name!r}: need 0 <= "
                    f"plastic_freeze_onset < plastic_freeze_full <= 1, got {d0}, {d1}")
            self.plastic_freeze = (d0, d1)
        self.beta_p = float(beta_p)
        if self.beta_p < 0.0:
            raise ValueError(
                f"PhaseFieldDruckerPrager {self.name!r}: beta_p={self.beta_p} < 0 "
                "-- a negative weight would make plastic work HEAL the crack"
            )
        # The calibrated stress, and the energy the driving force subtracts.
        self.sigma_crit = None if sigma_crit is None else float(sigma_crit)
        if self.sigma_crit is None:
            self.psi_c = 0.0
        else:
            if self.sigma_crit < 0.0:
                raise ValueError(
                    f"PhaseFieldDruckerPrager {self.name!r}: "
                    f"sigma_crit={self.sigma_crit} < 0 -- a negative initiation "
                    "stress has no meaning; use None for no threshold"
                )
            self.psi_c = self.sigma_crit ** 2 / (2.0 * self.E)
            # Above the tensile yield stress the voxel must yield before it can damage;
            # with beta_p = 0 the elastic energy may then never reach it.
            sig_t = self.sigma_y0 / (1.0 + self.a_f)
            if self.sigma_crit > sig_t and self.beta_p == 0.0:
                print(
                    f"WARNING: PhaseFieldDruckerPrager {self.name!r}: "
                    f"sigma_crit={self.sigma_crit:.4g} exceeds the uniaxial tensile "
                    f"yield stress sigma_y0/(1+a_f)={sig_t:.4g}, with beta_p=0.\n"
                    f"         Past yield the elastic energy grows only as fast as "
                    f"hardening allows, so the threshold may never be\n"
                    f"         reached and the material may never crack. Give "
                    f"beta_p > 0 so plastic work can drive it, or lower sigma_crit.",
                    file=sys.stderr)

    # ── the crack driving force ─────────────────────────────────────────
    def psi_split(self, eps_e: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        """
        Undegraded Amor split of the ELASTIC strain eps - eps_p, one voxel: (3, 3)
        -> (psi_pos, psi_neg); materialmodels.phasefield.splits, as PhaseFieldIsotropic.
        """
        return amor_split(eps_e, self.lam, self.mu)

    def driving_force(self, eps, eps_p, W_p):
        """
        One voxel: ``drive = max(psi_pos + beta_p W_p - psi_c, 0)`` and ``psi_pos``
        of sym(eps) - eps_p. Both are returned: drive feeds the damage solve,
        psi_pos is written as ``strain_energy_pos``.
        """
        eps_e = 0.5 * (eps + eps.T) - eps_p
        psi_pos, _ = self.psi_split(eps_e)
        drive = jnp.maximum(psi_pos + self.beta_p * W_p - self.psi_c, 0.0)
        return drive, psi_pos

    def driving_force_field(self, eps_field, eps_p_field, W_p_field):
        """
        ``driving_force`` per voxel: (3, 3, Nv) eps, (3, 3, Nv) eps_p, (Nv,) W_p ->
        (drive, psi_pos), (Nv,) each. Its presence is the assembly layer's dispatch
        marker; renaming it changes the path this material takes.
        """
        return jax.vmap(self.driving_force)(
            eps_field.transpose(2, 0, 1), eps_p_field.transpose(2, 0, 1), W_p_field
        )

    # ── degraded stress / tangent ───────────────────────────────────────
    def stress(self, eps, d, eps_p_prev, alpha_prev, W_p_prev):  # pyright: ignore[reportIncompatibleMethodOverride]
        """
        One-voxel degraded return mapping -> (sigma, (eps_p, alpha, W_p)). ``d`` is
        the second argument so a DruckerPrager-style (eps, eps_p, alpha) call
        cannot line up by accident.
        """
        eps = 0.5 * (eps + eps.T)
        I3 = jnp.eye(3)

        # The undegraded return: d appears nowhere in it.
        if self.plastic_freeze is None:
            sigma_eff, (eps_p, alpha) = super().stress(eps, eps_p_prev, alpha_prev)
        else:
            # Yield curve lifted by _freeze_offset(d), zero below the onset; a shallow
            # copy carries the lifted law so nothing on self mutates while tracing.
            lifted = copy.copy(self)
            lifted.hardening = OffsetHardening(self.hardening, self._freeze_offset(d))
            sigma_eff, (eps_p, alpha) = DruckerPrager.stress(
                lifted, eps, eps_p_prev, alpha_prev)

        p_eff = jnp.trace(sigma_eff) / 3.0
        s_eff = sigma_eff - p_eff * I3
        g = degradation_at2(d, k=self.k_res)

        # Amor at the stress level: g*<p>_+ + <p>_-, visibly exclusive branches.
        sigma = g * (s_eff + jnp.maximum(p_eff, 0.0) * I3) \
            + jnp.minimum(p_eff, 0.0) * I3

        # Plastic work from the effective stress, floored at 0: confined
        # non-associated flow (p < -sigma_y/(3(a_f - a_g)), ~ -233 MPa for the
        # example config) is not dissipative and must not un-drive the crack.
        dW_p = jnp.maximum(jnp.sum(sigma_eff * (eps_p - eps_p_prev)), 0.0)
        W_p = W_p_prev + dW_p

        return sigma, (eps_p, alpha, W_p)

    def _freeze_offset(self, d):
        """
        Yield offset switching plastic flow off as the voxel cracks:
        Y(d) = 1e3 sigma_y0 s^2, s = clip((d - d0)/(d1 - d0), 0, 1), with (d0, d1)
        the freeze onset/full; zero below d0, C1 there, ~1e2 sigma_y0 a tenth of
        the way. Near the cap the effective stress must be ~1e3x larger, and with
        flow allowed the apex hardens without limit (alpha 2-8, GPa pressures),
        driving the crack and wrecking the tangent; frozen, the voxel is degraded
        elastic (sim/sim/14_root_cause).
        """
        assert self.plastic_freeze is not None
        d0, d1 = self.plastic_freeze
        s = jnp.clip((d - d0) / (d1 - d0), 0.0, 1.0)
        return 1.0e3 * self.sigma_y0 * s * s

    def stress_and_tangent(self, eps, d, eps_p_prev, alpha_prev, W_p_prev):  # pyright: ignore[reportIncompatibleMethodOverride]
        """
        One-voxel degraded stress, consistent tangent (jax.jacfwd at fixed d, the
        staggered sub-solve's tangent) and updated state -> (sigma, C_tan,
        (eps_p, alpha, W_p)). Non-symmetric, see the module docstring.
        """
        sigma, C6, new_state = self.stress_and_tangent_mandel(eps, d, eps_p_prev, alpha_prev, W_p_prev)
        return sigma, mandel_to_tensor4(C6), new_state

    def stress_and_tangent_mandel(self, eps, d, eps_p_prev, alpha_prev, W_p_prev):  # pyright: ignore[reportIncompatibleMethodOverride]
        """``stress_and_tangent`` with the tangent as a (6, 6) Mandel matrix."""
        return stress_and_mandel_tangent(
            lambda e: self.stress(e, d, eps_p_prev, alpha_prev, W_p_prev), eps)

    def stress_and_tangent_field(self, eps_field, d_field, eps_p_field,  # pyright: ignore[reportIncompatibleMethodOverride]
                                 alpha_field, W_p_field):
        """
        ``stress_and_tangent_mandel`` per voxel: eps (3, 3, Nv), d, eps_p, alpha, W_p ->
        (sigma (3, 3, Nv), C6 (6, 6, Nv), state). Five arguments on purpose:
        not call-compatible with DruckerPrager's, so assemble_local_update cannot
        drive it undegraded.
        """
        sigma_vox, C_vox, (eps_p_vox, alpha_new, W_p_new) = jax.vmap(
            self.stress_and_tangent_mandel
        )(eps_field.transpose(2, 0, 1), d_field,
          eps_p_field.transpose(2, 0, 1), alpha_field, W_p_field)

        return (sigma_vox.transpose(1, 2, 0),
                C_vox.transpose(1, 2, 0),
                (eps_p_vox.transpose(1, 2, 0), alpha_new, W_p_new))

    def __repr__(self) -> str:
        tag = f" ({self.name})" if self.name else ""
        flow = "associated" if self.a_g == self.a_f else "non-associated"
        tip = (f", a_tip={self.a_tip:.3g}" if self.a_tip > 0.0 else " (sharp tip)")
        mode = "brittle" if self.beta_p == 0.0 else f"ductile, beta_p={self.beta_p:.3g}"
        thr = ("" if self.sigma_crit is None
               else f", sigma_crit={self.sigma_crit:.4g} (psi_c={self.psi_c:.4g})")
        frz = ("" if self.plastic_freeze is None
               else f", plastic flow frozen over d = {self.plastic_freeze[0]:.3g}"
                    f"..{self.plastic_freeze[1]:.3g}")
        return (f"PhaseFieldDruckerPrager{tag}: E={self.E:.3g}, nu={self.nu:.3g}, "
                f"Gc={self.Gc:.3g}, hardening={self.hardening}, "
                f"a_f={self.a_f:.3g}, a_g={self.a_g:.3g} ({flow}){tip}{thr}{frz}, "
                f"k_res={self.k_res:.3g} [{mode}]")
