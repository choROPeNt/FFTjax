"""
Drucker-Prager elastoplasticity with pluggable isotropic hardening; a
drop-in for J2Plasticity (same caller-threaded state (eps_p, alpha) and
stress / stress_and_tangent / stress_and_tangent_field surface), with
friction a_f and dilatancy a_g. a_f = a_g = 0 is J2 exactly.

Tangent by autodiff (notes/AUTODIFF_CONSTITUTIVE.md); beyond J2's two
gotchas (strain symmetrization, NaN-poisoned discarded branches) the
cone/apex return adds a third: the discarded branch must stay FINITE.

Limits:

- a_g = 0 with a capped sigma_y (H = 0, or a table past its last row): a
  tensile trial state with 3 a_f p_trial > sigma_y_max - a_tip has no
  admissible return (a cone closes at finite tension). Returned as NaN in
  stress, tangent and state, never as a plausible wrong stress. The real
  fix, a Rankine tension cut-off, is not built.
- ``a_tip > 0`` rounds the tensile vertex into a hyperbola. At the sharp
  vertex s = 0 and the tangent goes singular: on a confined uniaxial path
  its smallest eigenvalue falls 104 -> 0 between eps_11 = 0.024 and 0.030;
  with a_tip = 0.1 sigma_y0 it stays at 55 (13 at 0.060) and the stress
  moves under 1%. a_tip = 0 is the sharp cone, bit for bit.
"""

import sys
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from fftjax.materialmodels.base import MechanicalModel
from fftjax.materialmodels.inelastic.hardening import _BestIterate, resolve_hardening
from fftjax.materialmodels.tensors import mandel_to_tensor4, stress_and_mandel_tangent

if TYPE_CHECKING:
    from fftjax.materialmodels.inelastic.hardening import IsotropicHardening

_EPS_TINY = 1e-12

# Tip-rounded Newton iterations (a_tip > 0), unrolled: a batched while_loop
# runs to the worst voxel anyway. 6 reach machine precision over 9238
# sampled plastic states; 8 with margin.
_NEWTON_ITERS = 8

# General (non-affine) tip-rounded path: worst 23, median 3 over 15259 states.
_NEWTON_ITERS_GENERAL = 32

# Bracket doublings for that path: max 5, median 1. The affine path needs
# none, its bracket [0, q_trial] is guaranteed.
_BRACKET_DOUBLINGS = 8


class DruckerPrager(MechanicalModel):
    """
    Rate-independent Drucker-Prager plasticity, optionally non-associated.

        f = q + 3 a_f p - sigma_y(alpha),   g = q + 3 a_g p

    with q the von Mises stress and p = tr(sigma)/3: tension promotes yield,
    a_f = 0 is von Mises. a_g = a_f is associated (default), a_g < a_f the
    usual non-associated choice, a_g = 0 volume-preserving flow.

    Parameters
    ----------
    E, nu     : isotropic elastic constants
    sigma_y0  : initial yield stress, the shear-meridian intercept (not the
                uniaxial tensile strength once a_f > 0)
    H         : linear hardening modulus (0 = perfectly plastic)
    hardening : IsotropicHardening or ``{"law": ...}`` dict, instead of H;
                a non-affine law takes the slower general tip-rounded path
    a_f       : friction, 0 <= a_f < 1
    a_g       : dilatancy, 0 <= a_g <= a_f; None = a_f
    a_tip     : tip rounding of the tensile vertex (0 = sharp cone)
    name      : label
    k_res, Gc : phase-field bookkeeping, as LinearElasticIsotropic

    Calibration: sigma_t = sigma_y0/(1 + a_f), sigma_c = sigma_y0/(1 - a_f),
    so from m = sigma_c/sigma_t: a_f = (m - 1)/(m + 1), sigma_y0 =
    sigma_t (1 + a_f). From Mohr-Coulomb (phi, c, psi), outer cone:
    a_f = 2 sin(phi)/(3 - sin(phi)), a_g likewise with psi, sigma_y0 =
    6 c cos(phi)/(3 - sin(phi)) (inner cone: 3 + sin).
    """

    def __init__(self, E: float, nu: float, sigma_y0: float | None = None,
                 H: float | None = None, a_f: float | None = None,
                 a_g: float | None = None, a_tip: float = 0.0,
                 hardening: "IsotropicHardening | dict | None" = None,
                 name: str = "", k_res: float = 1e-6, Gc: float | None = None):
        self.E = float(E)
        self.nu = float(nu)
        self.hardening = resolve_hardening(hardening, sigma_y0, H, f"DruckerPrager {name!r}")
        # The virgin yield stress is a property of every law, not just the
        # linear one, and the a_tip check below needs it.
        self.sigma_y0 = self.hardening.sigma_y0
        # a_f has no meaningful default -- 0.0 would silently turn this into
        # von Mises -- so it stays required, just not positionally.
        if a_f is None:
            raise ValueError(
                f"DruckerPrager {name!r}: a_f is required. It is the friction "
                "coefficient; a_f = 0 is pressure-INsensitive von Mises, which "
                "is J2Plasticity, so there is no safe default to assume here"
            )
        self.a_f = float(a_f)
        self.a_g = float(a_f) if a_g is None else float(a_g)
        self.a_tip = float(a_tip)
        self.name = name
        self.k_res = float(k_res)
        self.Gc = float(Gc) if Gc is not None else None
        self.lam = self.E * self.nu / ((1.0 + self.nu) * (1.0 - 2.0 * self.nu))
        self.mu = self.E / (2.0 * (1.0 + self.nu))
        self.K = self.lam + 2.0 * self.mu / 3.0

        # Static floats: errors at construction, not per voxel inside jit.
        if not 0.0 <= self.a_f < 1.0:
            raise ValueError(
                f"DruckerPrager {self.name!r}: a_f={self.a_f} outside [0, 1) -- "
                "a_f < 0 inverts the pressure sensitivity (compression would "
                "promote yield), and a_f >= 1 gives an infinite compressive "
                "yield stress sigma_y0/(1 - a_f)"
            )
        if self.a_g < 0.0:
            raise ValueError(
                f"DruckerPrager {self.name!r}: a_g={self.a_g} < 0 -- negative "
                "dilatancy (plastic compaction under yield) is not supported"
            )
        # a_tip is likewise a static Python float -- validated once, here.
        if self.a_tip < 0.0:
            raise ValueError(
                f"DruckerPrager {self.name!r}: a_tip={self.a_tip} < 0 -- the tip "
                "rounding is a stress-dimensioned radius, a_tip = 0 being the "
                "classical sharp cone"
            )
        if self.a_tip > 0.0 and self.a_f == 0.0:
            raise ValueError(
                f"DruckerPrager {self.name!r}: a_tip={self.a_tip} with a_f=0 -- a "
                "pressure-INsensitive surface is a cylinder with no vertex to "
                "round, and the hyperbola would only shrink the yield stress to "
                f"sqrt(sigma_y^2 - a_tip^2). Drop a_tip, or set a_f > 0."
            )
        # Which tip-rounded solve runs is static, decided here once.
        self._tip_affine = (self.hardening.affine_segments() is not None)
        if self.a_tip >= self.sigma_y0:
            raise ValueError(
                f"DruckerPrager {self.name!r}: a_tip={self.a_tip} >= "
                f"sigma_y0={self.sigma_y0} -- the rounded surface meets the "
                "hydrostatic axis at p_tip = (sigma_y - a_tip)/(3*a_f), so "
                "a_tip >= sigma_y leaves zero (or negative) hydrostatic tensile "
                "strength. Typical values are a few percent of sigma_y0."
            )

        # Static conditioning of the tip-rounded solve: c = H + 9 K a_f a_g (surface
        # radius per unit dlam), k = 3 mu / c (stiffness of the local residual).
        segs = self.hardening.affine_segments()
        self._c_zero = None
        self._newton_iters = _NEWTON_ITERS
        if self.a_tip > 0.0 and segs is not None:
            c_static = (np.asarray(segs[2], dtype=float)
                        + 9.0 * self.K * self.a_f * self.a_g)
            # c == 0 exactly: consistency pins xi at xi_0, so q is closed-form
            # and needs no Newton at all (see _stress_hyperbolic).
            self._c_zero = c_static <= 0.0
            nz = c_static[c_static > 0.0]
            if nz.size:
                k_max = 3.0 * self.mu / float(nz.min())
                # Large k leans on bisection, about one iteration per halving: at k ~ 1.5e15,
                # 8 iterations leave |f| ~ 3e-3, 16 reach 8e-12.
                if k_max > 1.0e3:
                    self._newton_iters = min(
                        _NEWTON_ITERS + 4 * int(np.ceil(np.log10(k_max / 1.0e3))), 40)

        # Warn, not raise: below the limit this is a legitimate non-dilatant
        # frictional material, and every table at a_g = 0 has a plateau.
        if self._can_be_unreachable():
            p_lim = (self.hardening.sigma_y_max - self.a_tip) / (3.0 * self.a_f)
            why = (f"sigma_y is capped at {self.hardening.sigma_y_max:.4g} "
                   f"(perfectly plastic)" if self.hardening.sigma_y_max == self.sigma_y0
                   else f"sigma_y saturates at {self.hardening.sigma_y_max:.4g} "
                        f"(its table plateaus)")
            print(
                f"WARNING: DruckerPrager {self.name!r}: a_g = 0 (no dilatancy) with a "
                f"hardening law whose {why}.\n"
                f"         Plastic flow cannot change p and the surface cannot grow past "
                f"that ceiling, so trial\n"
                f"         states above p = {p_lim:.4g} MPa have no admissible return and "
                f"are returned as NaN.\n"
                f"         Fine below that pressure; give a_g > 0, an unbounded (linear, "
                f"H > 0) law, or a\n"
                f"         tension cut-off if the run needs to go past it.",
                file=sys.stderr)

    def _can_be_unreachable(self) -> bool:
        """
        Whether any trial state can lack a return: friction, no dilatancy and a
        ceiling on sigma_y (static).
        """
        return bool(self.a_f > 0.0 and self.a_g == 0.0
                    and np.isfinite(self.hardening.sigma_y_max))

    def _unreachable(self, p_trial) -> jnp.ndarray | None:
        """
        Per-voxel mask of trial states with no return, sigma_y_max < a_tip +
        3 a_f p_trial, or None when the parameters exclude it (static: free for
        any material with dilatancy or unbounded hardening). Elastic states can
        never trip it, so no plasticity gate is needed.
        """
        if not self._can_be_unreachable():
            return None
        return self.hardening.sigma_y_max < self.a_tip + 3.0 * self.a_f * p_trial

    @staticmethod
    def _nan_out(bad: jnp.ndarray | None, sigma: jnp.ndarray, eps_p: jnp.ndarray, alpha: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """
        NaN out unreachable states so they surface as a failed Newton step.
        stress() only: its derivative there is ZERO, not NaN, so
        stress_and_tangent NaNs C_tan separately.
        """
        if bad is None:
            return sigma, eps_p, alpha
        nan = jnp.asarray(jnp.nan, dtype=sigma.dtype)
        return (jnp.where(bad, nan, sigma),
                jnp.where(bad, nan, eps_p),
                jnp.where(bad, nan, alpha))

    def elastic_stiffness_tensor(self) -> jnp.ndarray:
        """(3, 3, 3, 3) elastic stiffness -- NOT the elastoplastic tangent."""
        d = jnp.eye(3)
        return (self.lam * jnp.einsum('ij,kl->ijkl', d, d)
                + self.mu * (jnp.einsum('ik,jl->ijkl', d, d)
                             + jnp.einsum('il,jk->ijkl', d, d)))

    def stiffness_tensor(
        self,
        eps: jnp.ndarray,
        eps_p_prev: jnp.ndarray,
        alpha_prev: jnp.ndarray,
    ) -> jnp.ndarray:
        """
        (3, 3, 3, 3) elastoplastic tangent at (eps, state), stress_and_tangent's
        C_tan (no major symmetry when a_g != a_f); call that directly when sigma is
        needed too.
        """
        _, C_tan, _ = self.stress_and_tangent(eps, eps_p_prev, alpha_prev)
        return C_tan

    def stress(
        self,
        eps: jnp.ndarray,
        eps_p_prev: jnp.ndarray,
        alpha_prev: jnp.ndarray,
    ) -> tuple[jnp.ndarray, tuple[jnp.ndarray, jnp.ndarray]]:
        """
        One-voxel return mapping: sharp cone (a_tip = 0) or tip-rounded
        hyperbola, dispatched statically at trace time.

        Parameters
        ----------
        eps        : (3, 3) total strain, symmetrized internally
        eps_p_prev : (3, 3) plastic strain of the last converged state
        alpha_prev : () accumulated equivalent plastic strain

        Returns
        -------
        sigma, (eps_p, alpha)
        """
        if self.a_tip > 0.0:
            return self._stress_hyperbolic(eps, eps_p_prev, alpha_prev)
        return self._stress_sharp(eps, eps_p_prev, alpha_prev)

    def _stress_sharp(
        self,
        eps: jnp.ndarray,
        eps_p_prev: jnp.ndarray,
        alpha_prev: jnp.ndarray,
    ) -> tuple[jnp.ndarray, tuple[jnp.ndarray, jnp.ndarray]]:
        """
        Closed-form sharp-cone return, two branches selected per voxel:

        - smooth cone: J2's radial return plus a volumetric correction; dlam =
          max(f_trial, 0)-driven, so the elastic case is the identity without an
          explicit where.
        - apex: a trial state past the vertex would flip the deviator (q < 0);
          the vertex return sets s = 0 and solves [*] for dalpha, so a_g = 0 stays
          finite. Its denominator vanishes only for H = 0 with a_f a_g = 0 (no
          return exists); floored, not raised, so configs that never get there run.

        Both branches are evaluated; a non-finite discarded one poisons the kept
        tangent through jnp.where, so the floored apex denominator and q_safe are
        load-bearing. Parameters and returns as stress().
        """
        eps = 0.5 * (eps + eps.T)
        I3 = jnp.eye(3)

        eps_e_trial = eps - eps_p_prev
        sigma_trial = (self.lam * jnp.trace(eps_e_trial) * I3
                       + 2.0 * self.mu * eps_e_trial)
        p_trial = jnp.trace(sigma_trial) / 3.0
        s_trial = sigma_trial - p_trial * I3
        # q_trial = 0 at a virgin state (a Newton zero guess): clamp so the sqrt's
        # gradient is 0, not NaN (as plasticity_j2).
        s_sq = jnp.sum(s_trial ** 2)
        q_trial = jnp.sqrt(1.5 * jnp.maximum(s_sq, _EPS_TINY))
        q_safe = jnp.where(q_trial > _EPS_TINY, q_trial, 1.0)

        # Smooth cone: equation [*] of materialmodels.inelastic.hardening at
        # A = q_trial + 3 a_f p_trial, B = 3 mu + 9 K a_f a_g; closed form for the
        # linear and piecewise-linear laws.
        B_cone = 3.0 * self.mu + 9.0 * self.K * self.a_f * self.a_g
        dlam = self.hardening.solve_return(
            q_trial + 3.0 * self.a_f * p_trial, B_cone, alpha_prev)
        # Radial return: the flow direction 1.5 s/q is the trial one (as J2), plus
        # the a_g I dilatancy term.
        n_dev = 1.5 * s_trial / q_safe
        s_cone = s_trial * (1.0 - 3.0 * self.mu * dlam / q_safe)
        sigma_cone = s_cone + (p_trial - 3.0 * self.K * self.a_g * dlam) * I3
        eps_p_cone = eps_p_prev + dlam * (n_dev + self.a_g * I3)
        alpha_cone = alpha_prev + dlam

        # Apex: [*] at A = 3 a_f p_trial, B = 9 K a_f a_g. Only has to stay finite
        # where discarded (floored denominator, see solve_return).
        B_apex = 9.0 * self.K * self.a_f * self.a_g
        dalpha_apex = self.hardening.solve_return(
            3.0 * self.a_f * p_trial, B_apex, alpha_prev)
        # s = 0: the whole trial deviator is absorbed as plastic strain,
        # s_trial/(2*mu) being its elastic-strain equivalent.
        sigma_apex = (p_trial - 3.0 * self.K * self.a_g * dalpha_apex) * I3
        eps_p_apex = (eps_p_prev + s_trial / (2.0 * self.mu)
                      + self.a_g * dalpha_apex * I3)
        alpha_apex = alpha_prev + dalpha_apex

        use_apex = (q_trial - 3.0 * self.mu * dlam) < 0.0
        sigma = jnp.where(use_apex, sigma_apex, sigma_cone)
        eps_p = jnp.where(use_apex, eps_p_apex, eps_p_cone)
        alpha = jnp.where(use_apex, alpha_apex, alpha_cone)

        # Same limit as the rounded branch at a_tip = 0: without dilatancy a capped
        # sigma_y leaves deeply tensile trial states with no return.
        sigma, eps_p, alpha = self._nan_out(
            self._unreachable(p_trial), sigma, eps_p, alpha)
        return sigma, (eps_p, alpha)

    def _solve_q_hyperbolic(self, q_trial, xi_trial, xi_0, c, k) -> jnp.ndarray:
        """
        Safeguarded Newton for q, the affine tip-rounded return's one unknown:

            Psi(q) = q (xi (1 + k) - k xi_0) - q_trial xi,   xi = sqrt(q^2 + a^2)

        (multiplied out: the divided form loses three orders of residual).
        Elementwise over segments (xi_0, c, k). [0, q_trial] brackets exactly one
        root for every plastic state (9238 sampled), but Psi is non-monotone in
        ~30% of them, so bisection backs Newton up (0.4% of steps).

        The bracket test is CLOSED: an open one rejects the converged root and
        bisects away from it, capping accuracy at ~1e-1 relative.
        """
        a = self.a_tip

        def psi_and_slope(q):
            # xi >= a_tip > 0: nothing below can be singular.
            xi = jnp.sqrt(q * q + a * a)
            psi = q * (xi * (1.0 + k) - k * xi_0) - q_trial * xi
            dpsi = (1.0 + k) * (xi + q * q / xi) - k * xi_0 - q_trial * q / xi
            return psi, dpsi

        # Start from the sharp-cone closed form -- exact in the a_tip -> 0
        # limit, so the rounding is only ever a small correction to solve for.
        dlam0 = jnp.maximum(xi_trial - xi_0, 0.0) / (3.0 * self.mu + c)
        q = jnp.clip(q_trial - 3.0 * self.mu * dlam0, 0.0, q_trial)
        lo = jnp.zeros_like(q_trial)
        hi = q_trial
        # The last iterate is not always the best: after converging it can bisect
        # away from the root (hardening._BestIterate; check 12, bug I7).
        best = _BestIterate(q)

        for _ in range(self._newton_iters):
            psi, dpsi = psi_and_slope(q)
            best.offer(q, psi)
            lo = jnp.where(psi < 0.0, q, lo)
            hi = jnp.where(psi >= 0.0, q, hi)
            slope = jnp.where(jnp.abs(dpsi) > _EPS_TINY, dpsi, 1.0)
            q_newton = q - psi / slope
            take = (q_newton >= lo) & (q_newton <= hi)
            q = jnp.where(take, q_newton, 0.5 * (lo + hi))
        best.offer(q, psi_and_slope(q)[0])
        q = best.x

        # Tangent from one Newton step AT the root (implicit function theorem), not
        # through the loop: there it depended on the path, and jit+vmap batching
        # could flip the Newton/bisection pick (196x off in check 12).
        q = jax.lax.stop_gradient(q)
        psi, dpsi = psi_and_slope(q)
        return q - psi / jnp.where(jnp.abs(dpsi) > _EPS_TINY, dpsi, 1.0)

    def _xi_and_slope(self, dlam, p_trial, alpha_prev) -> tuple[jnp.ndarray, jnp.ndarray]:
        """
        Radius xi = max(xi_raw, a_tip) consistency demands after ``dlam``, with
        xi_raw = sigma_y(alpha_prev + dlam) - 3 a_f p_trial + 9 K a_f a_g dlam, and
        its slope; the general tip-rounded path's only use of the hardening law.
        xi_raw is returned unclamped for the bracket estimate: clamping it where it
        goes negative makes the bracket miss the root.
        """
        xi_raw = (self.hardening.sigma_y(alpha_prev + dlam)
                  - 3.0 * self.a_f * p_trial
                  + 9.0 * self.K * self.a_f * self.a_g * dlam)
        xi = jnp.maximum(xi_raw, self.a_tip)
        # Below the tip the clamp is active, so xi is locally constant there
        # and its slope is exactly 0 -- not the law's slope.
        dxi = jnp.where(
            xi_raw > self.a_tip,
            self.hardening.dsigma_y(alpha_prev + dlam)
            + 9.0 * self.K * self.a_f * self.a_g,
            0.0,
        )
        return xi, dxi

    def _solve_dlam_hyperbolic(self, q_trial, xi_trial, p_trial, alpha_prev) -> tuple[jnp.ndarray, jnp.ndarray]:
        """
        Tip-rounded return for a non-affine hardening law (Voce): safeguarded Newton
        on R(dlam) = q + 3 mu dlam q/xi - q_trial, xi from _xi_and_slope,
        q = sqrt(xi^2 - a_tip^2). The fallback only: on 200k voxels the affine path
        takes 6-7 ms at any segment count, this one 23-43 ms (up to 23 iterations
        and 5 bracket doublings over a 15259-state sweep).

        Over that sweep R was non-decreasing in every state, R(0) >= 0 exactly the
        elastic states, and the rootless states exactly those _unreachable flags
        (956 of 956). R is flat below the tip and q has an infinite slope at the
        root, so the bisection fallback and slope floor are load-bearing. Closed
        bracket test, as _solve_q_hyperbolic.
        """
        # Upper bracket: xi is non-decreasing and xi <= xi_trial at the root. Seed
        # with the sharp-cone closed form, then double: no closed-form bound holds
        # for every law (plateaus and saturating Voce have slope 0).
        _, dxi_0 = self._xi_and_slope(0.0, p_trial, alpha_prev)
        xi_0_raw = (self.hardening.sigma_y(alpha_prev)
                    - 3.0 * self.a_f * p_trial)
        hi = jnp.maximum(
            jnp.maximum(xi_trial - xi_0_raw, 0.0)
            / jnp.maximum(3.0 * self.mu + dxi_0, _EPS_TINY),
            _EPS_TINY,
        )

        def _q_of(xi):
            return jnp.sqrt(jnp.maximum(xi * xi - self.a_tip * self.a_tip, 0.0))

        def value(dlam):
            """R alone: bracketing needs only its sign."""
            xi, _ = self._xi_and_slope(dlam, p_trial, alpha_prev)
            q = _q_of(xi)
            return q + 3.0 * self.mu * dlam * (q / xi) - q_trial

        def residual(dlam):
            xi, dxi = self._xi_and_slope(dlam, p_trial, alpha_prev)
            q = _q_of(xi)
            q_safe = jnp.maximum(q, _EPS_TINY)
            R = q + 3.0 * self.mu * dlam * (q / xi) - q_trial
            dR = (xi * dxi / q_safe
                  + 3.0 * self.mu * (q / xi
                                     + dlam * self.a_tip * self.a_tip * dxi
                                     / (xi * xi * q_safe)))
            return R, dR

        for _ in range(_BRACKET_DOUBLINGS):
            hi = jnp.where(value(hi) < 0.0, 2.0 * hi, hi)

        lo = jnp.zeros_like(hi)
        dlam = 0.5 * (lo + hi)
        # Best iterate, not the last: R is monotone with one root, so the smallest
        # |R| is closest (hardening._BestIterate).
        best = _BestIterate(dlam)
        for _ in range(_NEWTON_ITERS_GENERAL):
            R, dR = residual(dlam)
            best.offer(dlam, R)
            lo = jnp.where(R < 0.0, dlam, lo)
            hi = jnp.where(R >= 0.0, dlam, hi)
            slope = jnp.where(jnp.abs(dR) > _EPS_TINY, dR, 1.0)
            dlam_newton = dlam - R / slope
            take = (dlam_newton >= lo) & (dlam_newton <= hi)
            dlam = jnp.where(take, dlam_newton, 0.5 * (lo + hi))
        best.offer(dlam, value(dlam))
        dlam = jnp.maximum(best.x, 0.0)

        xi_new, _ = self._xi_and_slope(dlam, p_trial, alpha_prev)
        return dlam, _q_of(xi_new)

    def _stress_hyperbolic(
        self,
        eps: jnp.ndarray,
        eps_p_prev: jnp.ndarray,
        alpha_prev: jnp.ndarray,
    ) -> tuple[jnp.ndarray, tuple[jnp.ndarray, jnp.ndarray]]:
        """
        One-voxel tip-rounded return on the smooth surface and potential

            f = sqrt(q^2 + a_tip^2) + 3 a_f p - sigma_y,   g = sqrt(q^2 + a_tip^2) + 3 a_g p

        (both rounded, or the flow rule keeps the corner), crossing the
        hydrostatic axis at p_tip = (sigma_y - a_tip)/(3 a_f). Rounded, the return
        keeps q > 0 and the tangent a finite deviatoric stiffness for the CG.

        The flow stays radial in the deviatoric plane, s (1 + 3 mu dlam/xi) =
        s_trial and p = p_trial - 3 K a_g dlam, and consistency makes xi affine in
        dlam per segment of a piecewise-affine law: xi_0j = sig_j + H_j (alpha_prev
        - alpha_j) - 3 a_f p_trial, c_j = H_j + 9 K a_f a_g. That gives the scalar
        equation of _solve_q_hyperbolic; a smooth law takes _solve_dlam_hyperbolic.
        c is floored as in hardening.solve_return (H = 0 with a_f a_g = 0 has no
        return). Parameters and returns as stress().
        """
        eps = 0.5 * (eps + eps.T)
        I3 = jnp.eye(3)
        a = self.a_tip

        eps_e_trial = eps - eps_p_prev
        sigma_trial = (self.lam * jnp.trace(eps_e_trial) * I3
                       + 2.0 * self.mu * eps_e_trial)
        p_trial = jnp.trace(sigma_trial) / 3.0
        s_trial = sigma_trial - p_trial * I3
        # Same guard, same reason, as _stress_sharp: q_trial = ||s_trial||
        # sits exactly on sqrt's singular point at a virgin state.
        s_sq = jnp.sum(s_trial ** 2)
        q_trial = jnp.sqrt(1.5 * jnp.maximum(s_sq, _EPS_TINY))
        q_safe = jnp.where(q_trial > _EPS_TINY, q_trial, 1.0)

        xi_trial = jnp.sqrt(q_trial ** 2 + a * a)
        f_trial = xi_trial + 3.0 * self.a_f * p_trial - self.hardening.sigma_y(alpha_prev)

        # Static dispatch: the affine path (every law in this package) or the
        # general one for a smooth law.
        if self._tip_affine:
            # Affine coefficients per segment, shape (n_seg,); one segment for
            # LinearHardening, the original scalar solve.
            segments = self.hardening.affine_segments()
            assert segments is not None   # _tip_affine
            alpha_lo, sigma_lo, H_seg, _ = segments
            xi_0 = sigma_lo + H_seg * (alpha_prev - alpha_lo) - 3.0 * self.a_f * p_trial
            c = jnp.maximum(H_seg + 9.0 * self.K * self.a_f * self.a_g, _EPS_TINY)
            k = 3.0 * self.mu / c

            # Pick the root's segment BEFORE solving: solving every segment costs
            # 3.80 + 5.64 n_seg ms on 200k voxels (sharp cone ~3.9 ms flat), and jacfwd
            # carries tangents through all of them.
            #
            # At each interior breakpoint alpha_b compare the multiplier consistency needs
            # to reach it, dlam_c = alpha_b - alpha_prev, with the one the radial return
            # needs to land on that surface, dlam_r = xi_c (q_trial - q_c)/(3 mu q_c),
            # xi_c = sigma_y(alpha_b) - 3 a_f p_trial + 9 K a_f a_g dlam_c. dlam_r >
            # dlam_c means the root lies above, so their count is the segment index.
            # This is provably monotone (dlam_r decreases, dlam_c increases); the sign of
            # R(dlam) is not -- it picked wrong segments and moved stresses by 130 MPa.
            #
            # Interior breakpoints only: the last segment is unbounded and 0*inf is NaN.
            brk_dlam = jnp.maximum(alpha_lo[1:] - alpha_prev, 0.0)
            # xi < a_tip happens where hardening cannot meet a strongly tensile p_trial;
            # clamped, dlam_r is huge: 'the root is further up'.
            brk_xi = jnp.maximum(
                sigma_lo[1:] - 3.0 * self.a_f * p_trial
                + 9.0 * self.K * self.a_f * self.a_g * brk_dlam, a)
            brk_q = jnp.sqrt(jnp.maximum(brk_xi ** 2 - a * a, _EPS_TINY))
            brk_dlam_r = brk_xi * (q_trial - brk_q) / (3.0 * self.mu * brk_q)
            # Integer, so no tangent flows through the selection; empty for
            # LinearHardening (bit for bit the single-segment path).
            #
            # A breakpoint at or below alpha_prev counts unconditionally: on a plateau the
            # test is 0 vs 0 up to round-off for a state on the surface, reads it as
            # elastic, and the segment below returns q > q_trial (bug I7).
            j = jnp.sum((brk_dlam_r > brk_dlam) | (alpha_lo[1:] <= alpha_prev))

            xi_0_j, c_j, k_j = xi_0[j], c[j], k[j]
            q_seg = self._solve_q_hyperbolic(q_trial, xi_trial, xi_0_j, c_j, k_j)
            # c == 0 (perfectly plastic segment, no dilatancy) pins xi at xi_0: q in
            # closed form, bypassing the solve. Static, so free elsewhere.
            if self._c_zero is not None and bool(self._c_zero.any()):
                q_pin = jnp.clip(jnp.sqrt(jnp.maximum(xi_0_j ** 2 - a * a, _EPS_TINY)),
                                 0.0, q_trial)
                q_seg = jnp.where(jnp.asarray(self._c_zero)[j], q_pin, q_seg)
            # dlam from the radial return, not (xi - xi_0)/c: c vanishes on the plateau
            # of a non-dilatant material, and dividing round-off by _EPS_TINY left the
            # state O(100 MPa) off the surface.
            xi_seg = jnp.sqrt(q_seg ** 2 + a * a)
            q_den = jnp.maximum(q_seg, _EPS_TINY)
            dlam_seg = jnp.maximum(
                xi_seg * (q_trial - q_seg) / (3.0 * self.mu * q_den), 0.0)

            # Elastic states have no root in [0, q_trial]: select the exact elastic answer
            # (the discarded solve stays finite, so it cannot poison the tangent).
            q_new = jnp.where(f_trial > 0.0, q_seg, q_trial)
            dlam = jnp.where(f_trial > 0.0, dlam_seg, 0.0)
        else:
            dlam_gen, q_gen = self._solve_dlam_hyperbolic(
                q_trial, xi_trial, p_trial, alpha_prev)
            # Same elastic selection as the affine path.
            q_new = jnp.where(f_trial > 0.0, q_gen, q_trial)
            dlam = jnp.where(f_trial > 0.0, dlam_gen, 0.0)

        xi_new = jnp.sqrt(q_new ** 2 + a * a)

        # q is homogeneous of degree 1 in s and the return is radial, so the
        # updated deviator is just the trial one rescaled.
        s_new = s_trial * (q_new / q_safe)
        p_new = p_trial - 3.0 * self.K * self.a_g * dlam
        sigma = s_new + p_new * I3
        eps_p = eps_p_prev + dlam * (1.5 * s_new / xi_new + self.a_g * I3)
        alpha = alpha_prev + dlam

        sigma, eps_p, alpha = self._nan_out(
            self._unreachable(p_trial), sigma, eps_p, alpha)
        return sigma, (eps_p, alpha)

    def stress_and_tangent(
        self,
        eps: jnp.ndarray,
        eps_p_prev: jnp.ndarray,
        alpha_prev: jnp.ndarray,
    ) -> tuple[jnp.ndarray, jnp.ndarray, tuple[jnp.ndarray, jnp.ndarray]]:
        """
        One-voxel stress, consistent tangent (jax.jacfwd of stress(), sigma via
        has_aux) and updated state -> (sigma, C_tan, (eps_p, alpha)).

        No major symmetry when a_g != a_f: correct for non-associated flow; do not
        symmetrize, Newton needs it. CG then runs on a non-symmetric operator,
        which converges in practice (test_materialmodels_drucker_prager check 6,
        a_f = 0.13, a_g = 0.05); a strongly non-associated stall is this, not a
        return-mapping bug. Unreachable states are NaN in all outputs.
        """
        sigma, C6, new_state = self.stress_and_tangent_mandel(eps, eps_p_prev, alpha_prev)
        return sigma, mandel_to_tensor4(C6), new_state

    def stress_and_tangent_mandel(self, eps, eps_p_prev, alpha_prev) -> tuple[jnp.ndarray, jnp.ndarray, tuple[jnp.ndarray, jnp.ndarray]]:
        """``stress_and_tangent`` with the tangent as a (6, 6) Mandel matrix."""
        sigma, C6, new_state = stress_and_mandel_tangent(
            lambda e: self.stress(e, eps_p_prev, alpha_prev), eps)
        if self._can_be_unreachable():
            # _nan_out's where passes on a constant NaN's ZERO tangent, which would read
            # as a singular vertex tangent. NaN C_tan here, not via sigma * nan in
            # stress(): that NaNs the reverse-mode gradient of every reachable state.
            C6 = jnp.where(jnp.all(jnp.isfinite(sigma)), C6, jnp.asarray(jnp.nan, dtype=C6.dtype))
        return sigma, C6, new_state

    def stress_and_tangent_field(
        self,
        eps_field: jnp.ndarray,
        eps_p_field: jnp.ndarray,
        alpha_field: jnp.ndarray,
    ) -> tuple[jnp.ndarray, jnp.ndarray, tuple[jnp.ndarray, jnp.ndarray]]:
        """
        ``stress_and_tangent_mandel`` per voxel, J2Plasticity's signature: eps
        (3, 3, Nv), eps_p (3, 3, Nv), alpha (Nv,) -> (sigma, C6 (6, 6, Nv), state).
        """
        eps_vox   = eps_field.transpose(2, 0, 1)    # (Nv, 3, 3)
        eps_p_vox = eps_p_field.transpose(2, 0, 1)  # (Nv, 3, 3)

        sigma_vox, C_vox, (eps_p_new_vox, alpha_new) = jax.vmap(
            self.stress_and_tangent_mandel
        )(eps_vox, eps_p_vox, alpha_field)

        sigma_field  = sigma_vox.transpose(1, 2, 0)        # (3, 3, Nv)
        C_field      = C_vox.transpose(1, 2, 0)            # (6, 6, Nv)
        eps_p_field  = eps_p_new_vox.transpose(1, 2, 0)    # (3, 3, Nv)
        return sigma_field, C_field, (eps_p_field, alpha_new)

    def __repr__(self) -> str:
        tag = f" ({self.name})" if self.name else ""
        flow = "associated" if self.a_g == self.a_f else "non-associated"
        if self.a_tip > 0.0:
            p_tip = (self.sigma_y0 - self.a_tip) / (3.0 * self.a_f)
            tip = f", a_tip={self.a_tip:.3g} (rounded, p_tip={p_tip:.3g})"
        else:
            tip = " (sharp tip)"
        return (f"DruckerPrager{tag}: E={self.E:.3g}, nu={self.nu:.3g}, "
                f"hardening={self.hardening}, "
                f"a_f={self.a_f:.3g}, a_g={self.a_g:.3g} ({flow}){tip}")
