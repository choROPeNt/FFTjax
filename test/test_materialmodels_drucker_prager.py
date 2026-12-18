"""
materialmodels.inelastic.plasticity_drucker_prager
.DruckerPrager -- the pressure-sensitive drop-in replacement for
J2Plasticity.

Fifteen checks
--------------
1. J2 degeneracy: with a_f = a_g = 0 the Drucker-Prager cone IS the von
   Mises cylinder, so stress, tangent AND updated state must reproduce
   J2Plasticity's to machine precision over random strains and random
   prior states. The strongest available correctness check, same argument
   as test_solvers_displacement_nonlinear's [1]: it compares against an
   independently-verified model rather than trusting the new code alone.
2. Uniaxial yield asymmetry: the surface implies sigma_t = sigma_y0/(1+a_f)
   in tension and sigma_c = sigma_y0/(1-a_f) in compression -- the property
   a_f is actually calibrated from, so it's what a config author gets wrong
   first.
3. Consistency: every plastically-returned state must sit ON the yield
   surface, f = q + 3*a_f*p - sigma_y(alpha) = 0, cone and apex
   branches alike, with no NaN in stress, tangent or state.
4. Apex return: a strongly hydrostatic-tensile trial state must return to
   the cone's vertex exactly (q = 0, f = 0) with a finite tangent, for
   associated, weakly-dilatant AND zero-dilatancy flow -- the a_g = 0 case
   being the one whose apex formula would divide by zero if parametrized
   by the volumetric plastic strain instead of by dalpha (see stress()).
5. Consistent tangent: jacfwd's tangent must match a central finite
   difference of stress() on both branches; and its major symmetry must
   hold for associated flow (a_g = a_f) and genuinely FAIL for
   non-associated flow -- the documented, physically-correct behaviour,
   asserted so it can't silently regress into a symmetrized approximation.
6. Drop-in through the real solver: assemble_local_update +
   solve_displacement_based_nonlinear must run a DruckerPrager matrix with
   no change to either (they duck-type on stress_and_tangent_field), and
   macroscopic tension must yield strictly more voxels than compression of
   the same magnitude -- the pressure sensitivity surviving homogenization,
   which is the whole point of the model over J2.
7. a_tip -> 0 limit: the rounded model must collapse onto the sharp one as
   the rounding vanishes, and at the right RATE -- O(a_tip^2) deep in the
   cone. A wrong rate catches a broken return mapping long before a wrong
   limit would.
8. Rounded consistency: every plastic state sits on the rounded surface,
   and every ELASTIC state is exactly elastic (the sub-yield branch selects
   the trial state rather than bisecting toward it).
9. Rounded consistent tangent vs central finite differences.
10. The point of tip rounding: past the vertex the sharp tangent's
   symmetric part must lose positive definiteness and the rounded one must
   not -- the regression guard on the singular-CG-operator failure a_tip
   exists to prevent.
11. Tabulated hardening (materialmodels.inelastic.hardening) through the
   full return mapping: checks 3/4 again with a piecewise-linear
   sigma_y(alpha), so the surface MOVES with alpha in a way no single H
   reproduces. The load-bearing states are the ones whose alpha crosses a
   table breakpoint within one return -- the case the closed form does a
   segment search to get right.
12. Tabulated hardening AND tip rounding together: the one branch both
   features touch. Tangent checked only WITHIN a segment, since a
   piecewise-linear law is genuinely kinked at its breakpoints.
13. The response follows the TABLE: checks 11/12 verify f = 0 against the
   law the model was handed, this verifies the law is the one the config
   asked for -- a monotone uniaxial sweep must trace the tabulated curve
   through both slopes and onto the plateau, and must be distinguishable
   from the linear law it replaces.
14. Unreachable states are LOUD: with a_g = 0 and a capped sigma_y, trial
   states past the cone's closing pressure have no return. Stress, tangent
   and state must all be NaN exactly there -- the tangent included, which
   jnp.where alone leaves as a silent zero block -- and finite everywhere
   else, on both tips. Through the nonlinear solver, such a load must come
   back unconverged, and one just below it must still converge.
15. A SMOOTH (Voce) hardening law, on the sharp AND the rounded tip. The
   tip-rounded return used to need sigma_y piecewise affine -- it decomposed
   the law into segments and pre-selected the one holding the root -- and
   rejected anything else at construction. It now solves for the plastic
   multiplier, where xi is explicit in the unknown and only sigma_y/dsigma_y
   are ever evaluated, so any law works. This asserts the functionality that
   bought, across all three flow regimes including a_g = 0, where Voce's
   saturation makes the _unreachable limit live.

16. A return mapping is a projection: re-returning its own converged state
   moves nothing. For every law shape the tip-rounded return dispatches on
   (linear; table with ideal tail -> affine path with segment pick; table
   with exponential tail -> general path), on both tips, under jit + vmap.
   The tabulated + rounded-tip return used to fail this on the plateau
   (bug I7, stress off by up to 1e16 relative at ~0.5 % of states). Plus
   the exponential tail's tangent against finite differences.
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import sys
sys.path.insert(0, "src")

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

from typing import cast
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fftjax.generation.rve import make_square_composite_rve
from fftjax.materialmodels.assembly import assemble_local_update
from fftjax.materialmodels.elastic.isotropic import LinearElasticIsotropic
from fftjax.materialmodels.inelastic.hardening import PiecewiseLinearHardening, build_hardening
from fftjax.materialmodels.inelastic.plasticity_drucker_prager import DruckerPrager
from fftjax.materialmodels.inelastic.plasticity_j2 import J2Plasticity
from fftjax.operators.green import build_freq_grid
from fftjax.solvers.elliptic.vector.displacement_based_nonlinear import solve_displacement_based_nonlinear

E, NU, SY, H = 3.76e3, 0.39, 50.0, 1.0e3
rng = np.random.default_rng(0)


def _q_p(sigma):
    """von Mises equivalent stress and mean stress of a (..., 3, 3) stress."""
    p = jnp.trace(sigma, axis1=-2, axis2=-1) / 3.0
    s = sigma - p[..., None, None] * jnp.eye(3)
    return jnp.sqrt(1.5 * jnp.sum(s ** 2, axis=(-2, -1))), p


A_F = 0.25

phase_np, n, L, _ = make_square_composite_rve(phi=0.5, r_fiber=0.005, dx=0.0002, N_min=16, nz=1)
Nv = int(np.prod(n))
phase = jnp.array(phase_np.reshape(-1))
xi_flat = build_freq_grid(n, L)

rng7 = np.random.default_rng(3)
states7 = [(jnp.array(0.5 * (x + x.T)), jnp.array(0.5 * (y + y.T)), jnp.array(abs(z)))
           for x, y, z in ((rng7.normal(scale=.035, size=(3, 3)),
                            rng7.normal(scale=.008, size=(3, 3)),
                            rng7.normal(scale=.02)) for _ in range(400))]

dp_h = DruckerPrager(E=E, nu=NU, sigma_y0=SY, H=H, a_f=A_F, a_g=0.05, a_tip=0.1 * SY)

TABLE = [[0.00, SY], [0.02, 64.0], [0.08, 70.0]]     # slopes 700, 100, then plateau
dp_pw = DruckerPrager(E=E, nu=NU, hardening={"law": "piecewise_linear", "table": TABLE},
                      a_f=A_F, a_g=0.05)
pw_law = cast(PiecewiseLinearHardening, dp_pw.hardening)

rng11 = np.random.default_rng(11)
M11 = 1500
eps11_b = jnp.array(rng11.normal(scale=.05, size=(M11, 3, 3)))
eps11_b = 0.5 * (eps11_b + eps11_b.transpose(0, 2, 1))
epp11_b = jnp.array(rng11.normal(scale=.01, size=(M11, 3, 3)))
epp11_b = 0.5 * (epp11_b + epp11_b.transpose(0, 2, 1))
al11_b = jnp.abs(jnp.array(rng11.normal(scale=.04, size=(M11,))))


def test_j2_degeneracy():
    # ── 1. J2 degeneracy ─────────────────────────────────────────────────────────

    j2  = J2Plasticity(E=E, nu=NU, sigma_y0=SY, H=H)
    dp0 = DruckerPrager(E=E, nu=NU, sigma_y0=SY, H=H, a_f=0.0, a_g=0.0)

    N = 300
    eps_r   = jnp.array(rng.normal(scale=0.02, size=(N, 3, 3)))
    eps_p_r = jnp.array(rng.normal(scale=0.005, size=(N, 3, 3)))
    eps_p_r = 0.5 * (eps_p_r + eps_p_r.transpose(0, 2, 1))
    alpha_r = jnp.abs(jnp.array(rng.normal(scale=0.01, size=N)))

    s_j2, C_j2, (ep_j2, al_j2) = jax.jit(jax.vmap(j2.stress_and_tangent))(eps_r, (eps_p_r, alpha_r))
    s_dp, C_dp, (ep_dp, al_dp) = jax.jit(jax.vmap(dp0.stress_and_tangent))(eps_r, (eps_p_r, alpha_r))

    d_sigma = float(jnp.max(jnp.abs(s_j2 - s_dp)))
    d_C     = float(jnp.max(jnp.abs(C_j2 - C_dp)))
    d_eps_p = float(jnp.max(jnp.abs(ep_j2 - ep_dp)))
    d_alpha = float(jnp.max(jnp.abs(al_j2 - al_dp)))
    print(f"[1] J2 degeneracy over {N} random states: max|dsigma|={d_sigma:.3e}  max|dC|={d_C:.3e}  "
          f"max|deps_p|={d_eps_p:.3e}  max|dalpha|={d_alpha:.3e}")
    assert float(jnp.max(al_j2)) > 0.0, "degeneracy check never engaged the plastic branch"
    assert d_sigma < 1e-9 * float(jnp.max(jnp.abs(s_j2)))
    assert d_C     < 1e-9 * float(jnp.max(jnp.abs(C_j2)))
    assert d_eps_p < 1e-12 and d_alpha < 1e-12


def test_tension_compression_asymmetry():
    # ── 2. uniaxial tension/compression yield asymmetry ─────────────────────────

    dp_pp = DruckerPrager(E=E, nu=NU, sigma_y0=SY, H=0.0, a_f=A_F, a_g=A_F)  # perfectly plastic


    def _uniaxial_yield(model, sign, n_scan=40001, e_max=0.05):
        """Last stress before the plastic branch engages along uniaxial stress-free-lateral strain."""
        scan = jax.jit(jax.vmap(lambda exx: model.stress(
            jnp.diag(jnp.array([exx, -NU * exx, -NU * exx])), (jnp.zeros((3, 3)), jnp.array(0.0)),
        )))
        xs = jnp.array(np.linspace(0.0, sign * e_max, n_scan))
        sigma, (_, alpha) = scan(xs)
        i = int(np.argmax(np.array(alpha) > 1e-14)) - 1
        assert i > 0, "uniaxial scan never yielded -- widen e_max"
        return float(sigma[i, 0, 0])


    sig_t, sig_c = _uniaxial_yield(dp_pp, +1), _uniaxial_yield(dp_pp, -1)
    exact_t, exact_c = SY / (1.0 + A_F), -SY / (1.0 - A_F)
    print(f"[2] uniaxial yield (a_f={A_F}): tension {sig_t:+.4f} vs exact {exact_t:+.4f}   "
          f"compression {sig_c:+.4f} vs exact {exact_c:+.4f}")
    # tolerance is the scan resolution itself, not the model's: the sampled point
    # is the last ELASTIC one before yield, so it undershoots by up to one step.
    assert abs(sig_t - exact_t) < 1e-2 and abs(sig_c - exact_c) < 1e-2


def test_consistency_and_apex_return():
    # ── 3/4. consistency, finiteness, apex return ───────────────────────────────

    dp = DruckerPrager(E=E, nu=NU, sigma_y0=SY, H=H, a_f=A_F, a_g=0.05)

    M = 2000
    eps_big = jnp.array(rng.normal(scale=0.05, size=(M, 3, 3)))
    sigma_m, C_m, (eps_p_m, alpha_m) = jax.jit(jax.vmap(dp.stress_and_tangent))(
        eps_big, (jnp.zeros((M, 3, 3)), jnp.zeros(M))
    )
    q_m, p_m = _q_p(sigma_m)
    f_m = q_m + 3.0 * dp.a_f * p_m - dp.hardening.sigma_y(alpha_m)
    plastic = np.array(alpha_m) > 1e-14
    apex    = np.array(q_m) < 1e-6
    f_scale = float(dp.sigma_y0)

    n_cone, n_apex = int((plastic & ~apex).sum()), int((plastic & apex).sum())
    worst_f = float(np.max(np.abs(np.array(f_m)[plastic])))
    print(f"[3] {int(plastic.sum())}/{M} plastic ({n_cone} cone, {n_apex} apex): "
          f"max|f| after return = {worst_f:.3e} (sigma_y0 = {f_scale:g})")
    assert n_cone > 0 and n_apex > 0, "random sweep did not exercise both return branches"
    assert worst_f < 1e-9 * f_scale, "returned state does not lie on the yield surface"
    assert not bool(jnp.any(jnp.isnan(sigma_m))), "NaN in stress"
    assert not bool(jnp.any(jnp.isnan(C_m))), "NaN in tangent"
    assert not bool(jnp.any(jnp.isnan(eps_p_m))), "NaN in plastic strain"

    # the virgin state (eps = eps_p = 0) is the exact point where d/deps sqrt(s:s)
    # is singular -- it must give the plain elastic tangent, not NaN.
    s_v, C_v, _ = dp.stress_and_tangent(jnp.zeros((3, 3)), (jnp.zeros((3, 3)), jnp.array(0.0)))
    assert bool(jnp.all(s_v == 0.0)) and bool(jnp.all(jnp.isfinite(C_v)))
    C_e = dp.elastic_stiffness_tensor()   # equal up to the Mandel sqrt(2) round trip (~1 ulp)
    assert float(jnp.max(jnp.abs(C_v - C_e))) <= 1e-14 * float(jnp.max(jnp.abs(C_e))), \
        "virgin-state tangent is not the elastic stiffness"

    eps_hyd = jnp.eye(3) * 0.05  # far past the cone vertex in hydrostatic tension
    for a_g in (A_F, 0.05, 0.0):
        m = DruckerPrager(E=E, nu=NU, sigma_y0=SY, H=H, a_f=A_F, a_g=a_g)
        s_a, C_a, (_, al_a) = m.stress_and_tangent(eps_hyd, (jnp.zeros((3, 3)), jnp.array(0.0)))
        q_a, p_a = _q_p(s_a)
        f_a = float(q_a) + 3.0 * A_F * float(p_a) - (SY + H * float(al_a))
        print(f"[4] apex return a_g={a_g:.2f}: q={float(q_a):.3e}  p={float(p_a):.4f}  "
              f"alpha={float(al_a):.4e}  f={f_a:+.3e}  tangent finite={bool(jnp.all(jnp.isfinite(C_a)))}")
        assert float(q_a) < 1e-9, "apex return left a nonzero deviatoric stress"
        assert abs(f_a) < 1e-9 * f_scale
        assert float(al_a) > 0.0
        assert bool(jnp.all(jnp.isfinite(C_a))), "apex tangent is not finite"


def test_consistent_tangent():
    # ── 5. consistent tangent vs finite differences, and its major symmetry ─────

    def _tangent_report(model, n_samples=60, h=1e-7):
        worst = {"cone": (0.0, 0), "apex": (0.0, 0)}
        worst_asym = 0.0
        for _ in range(n_samples):
            e = jnp.array(rng.normal(scale=0.03, size=(3, 3)))
            e = 0.5 * (e + e.T)
            sigma, C, (_, alpha) = model.stress_and_tangent(e, (jnp.zeros((3, 3)), jnp.array(0.0)))
            if float(alpha) <= 1e-14:
                continue  # elastic: tangent is trivially the elastic stiffness
            q, _ = _q_p(sigma)
            key = "apex" if float(q) < 1e-6 else "cone"
            scale = float(jnp.max(jnp.abs(C)))
            err = 0.0
            for i in range(3):
                for j in range(3):
                    d = np.zeros((3, 3)); d[i, j] += 0.5; d[j, i] += 0.5
                    d = jnp.array(d)
                    sp, _ = model.stress(e + h * d, (jnp.zeros((3, 3)), jnp.array(0.0)))
                    sm, _ = model.stress(e - h * d, (jnp.zeros((3, 3)), jnp.array(0.0)))
                    err = max(err, float(jnp.max(jnp.abs(
                        (sp - sm) / (2.0 * h) - jnp.einsum("ijkl,kl->ij", C, d)
                    ))))
            prev, cnt = worst[key]
            worst[key] = (max(prev, err / scale), cnt + 1)
            worst_asym = max(worst_asym, float(jnp.max(jnp.abs(C - C.transpose(2, 3, 0, 1)))) / scale)
        return worst, worst_asym


    for a_g, associated in ((A_F, True), (0.05, False)):
        m = DruckerPrager(E=E, nu=NU, sigma_y0=SY, H=H, a_f=A_F, a_g=a_g)
        worst, asym = _tangent_report(m)
        (e_cone, n_c), (e_apex, n_a) = worst["cone"], worst["apex"]
        print(f"[5] a_g={a_g:.2f} ({'associated' if associated else 'non-associated'}): "
              f"FD-vs-jacfwd rel err cone({n_c})={e_cone:.2e} apex({n_a})={e_apex:.2e}   "
              f"rel major asymmetry={asym:.2e}")
        assert n_c > 0 and n_a > 0, "tangent check did not exercise both branches"
        assert e_cone < 1e-6 and e_apex < 1e-6, "consistent tangent disagrees with finite differences"
        if associated:
            assert asym < 1e-12, "associated flow must give a major-symmetric tangent"
        else:
            assert asym > 1e-3, ("non-associated flow must give a NON-symmetric tangent -- a symmetric "
                                 "one here means the dilatancy term stopped differing from the friction term")


def test_drop_in_through_nonlinear_solver():
    # ── 6. drop-in through assemble_local_update + the nonlinear solver ─────────


    materials = [
        DruckerPrager(E=E, nu=NU, sigma_y0=56.1, H=H, a_f=0.13, a_g=0.05, name="epoxy-DP"),
        LinearElasticIsotropic(E=70.0e3, nu=0.20, name="glass"),
    ]
    local_update, state0 = assemble_local_update(materials, phase)

    n_plastic = {}
    for label, sign in (("tension", +1.0), ("compression", -1.0)):
        eps_bar = jnp.zeros((3, 3)).at[0, 0].set(sign * 0.02)
        _, sigma, (_, alpha), converged, n_iter = solve_displacement_based_nonlinear(
            n, xi_flat, eps_bar, local_update, state0,
            toler_lin=1e-8, maxiter_lin=2000, toler_nr=1e-8, maxiter_nr=50,
        )
        n_plastic[label] = int(jnp.sum((alpha > 1e-12) & (phase == 0)))
        print(f"[6] macroscopic {label:11s}: converged={converged}  n_iter={n_iter:2d}  "
              f"plastic matrix voxels={n_plastic[label]}/{int(jnp.sum(phase == 0))}  "
              f"sigma_11_avg={float(jnp.mean(sigma[0, 0])):+.3f} MPa")
        assert converged, f"Newton did not converge under macroscopic {label}"
        assert not bool(jnp.any(jnp.isnan(sigma)))

    assert n_plastic["tension"] > n_plastic["compression"], (
        "Drucker-Prager showed no tension/compression asymmetry after homogenization -- "
        f"tension {n_plastic['tension']}, compression {n_plastic['compression']}"
    )


def test_tip_rounding_recovers_sharp_cone():
    # ── 7. tip rounding: a_tip -> 0 recovers the sharp cone ─────────────────────
    # The twin of check 1's a_f = a_g = 0 => J2 degeneracy: the rounded model must
    # collapse onto the sharp one as the rounding vanishes. The RATE matters as
    # much as the limit, and it is different in the two regions -- O(a_tip^2) away
    # from the vertex (a hyperbola asymptotes to its cone: sqrt(q^2+a^2) =
    # q + a^2/2q + ...) but only O(a_tip) at the vertex itself, where the two
    # surfaces genuinely differ by construction. A bug in the return mapping
    # shows up as the wrong rate long before it breaks the limit.

    dp_sharp = DruckerPrager(E=E, nu=NU, sigma_y0=SY, H=H, a_f=A_F, a_g=0.05)


    def _q_after_cone(st):
        """Sharp-cone residual q -- how far this state sits from the vertex."""
        e, ep, al = st
        ee = 0.5 * (e + e.T) - ep
        sig_t = dp_sharp.lam * jnp.trace(ee) * jnp.eye(3) + 2.0 * dp_sharp.mu * ee
        p_t = jnp.trace(sig_t) / 3.0
        q_t = float(jnp.sqrt(1.5 * jnp.sum((sig_t - p_t * jnp.eye(3)) ** 2)))
        dl = max(q_t + 3.0 * A_F * float(p_t) - (SY + H * float(al)), 0.0) / (
            3.0 * dp_sharp.mu + 9.0 * dp_sharp.K * A_F * 0.05 + H)
        return q_t - 3.0 * dp_sharp.mu * dl


    deep7 = [st for st in states7 if _q_after_cone(st) > 5.0]   # well inside the cone
    assert len(deep7) > 50, f"only {len(deep7)} deep-cone states sampled"

    errs7 = []
    for a_rel in (0.01, 0.003, 0.001):
        dp_r = DruckerPrager(E=E, nu=NU, sigma_y0=SY, H=H, a_f=A_F, a_g=0.05, a_tip=a_rel * SY)
        errs7.append(max(float(jnp.max(jnp.abs(dp_r.stress(st[0], st[1:])[0] - dp_sharp.stress(st[0], st[1:])[0])))
                         for st in deep7))
    rate7 = np.log(errs7[0] / errs7[-1]) / np.log(10.0)
    print(f"[7] a_tip -> 0 on {len(deep7)} deep-cone states: "
          f"max|d sigma| = {errs7[0]:.2e} -> {errs7[-1]:.2e}  (observed order {rate7:.2f})")
    assert errs7[-1] < errs7[0], "tip rounding does not vanish as a_tip -> 0"
    assert 1.7 < rate7 < 2.3, (
        f"deep in the cone the rounding must be a SECOND-order perturbation, "
        f"observed order {rate7:.2f} -- a first-order error there means the return "
        "mapping is wrong, not merely rounded"
    )


def test_rounded_consistency():
    # ── 8. rounded consistency, elastic exactness, finiteness ───────────────────
    # The rounded surface has no apex branch, so unlike check 3/4 there is only one
    # formula to satisfy -- but it must hold at EVERY plastic state, including the
    # deep-hydrostatic-tension ones that used to land on the vertex.

    worst_f8 = worst_el8 = 0.0
    n_pl8 = n_el8 = 0
    for e8, ep8, al8 in states7:
        sig8, (epn8, aln8) = dp_h.stress(e8, (ep8, al8))
        assert bool(jnp.all(jnp.isfinite(sig8))) and bool(jnp.all(jnp.isfinite(epn8))), \
            "non-finite stress/state from the rounded return"
        p8 = jnp.trace(sig8) / 3.0
        q8 = jnp.sqrt(1.5 * jnp.sum((sig8 - p8 * jnp.eye(3)) ** 2))
        f8 = float(jnp.sqrt(q8 ** 2 + dp_h.a_tip ** 2) + 3.0 * A_F * p8 - (SY + H * aln8))
        if float(aln8 - al8) > 1e-14:
            n_pl8 += 1
            worst_f8 = max(worst_f8, abs(f8))
        else:
            n_el8 += 1
            ee8 = 0.5 * (e8 + e8.T) - ep8
            st8 = dp_h.lam * jnp.trace(ee8) * jnp.eye(3) + 2.0 * dp_h.mu * ee8
            worst_el8 = max(worst_el8, float(jnp.max(jnp.abs(sig8 - st8))),
                            float(jnp.max(jnp.abs(epn8 - ep8))))
    print(f"[8] rounded: {n_pl8} plastic max|f|={worst_f8:.2e} (sigma_y0={SY:g}), "
          f"{n_el8} elastic max|sigma - sigma_trial|={worst_el8:.2e}")
    assert worst_f8 < 1e-8 * SY, f"rounded return left f = {worst_f8:.3e} != 0"
    # Elastic states must be EXACTLY elastic: the local solve has no root inside
    # its bracket below yield, so the exact trial state is selected rather than
    # bisected toward -- a regression here means that selection was dropped.
    assert worst_el8 == 0.0, (
        f"elastic states are not exactly elastic under the rounded return "
        f"(max deviation {worst_el8:.3e}) -- the sub-yield branch is bisecting "
        "toward q_trial instead of selecting it"
    )


def test_rounded_consistent_tangent():
    # ── 9. rounded consistent tangent vs finite differences ─────────────────────

    h9 = 1e-6
    worst9 = 0.0
    for e9, ep9, al9 in states7[:60]:
        _, C9, _ = dp_h.stress_and_tangent(e9, (ep9, al9))
        for i9 in range(3):
            for j9 in range(3):
                fd9 = (dp_h.stress(e9.at[i9, j9].add(h9), (ep9, al9))[0]
                       - dp_h.stress(e9.at[i9, j9].add(-h9), (ep9, al9))[0]) / (2.0 * h9)
                sym9 = 0.5 * (C9[:, :, i9, j9] + C9[:, :, j9, i9])
                worst9 = max(worst9, float(jnp.max(jnp.abs(fd9 - sym9)))
                             / max(float(jnp.max(jnp.abs(sym9))), 1.0))
    print(f"[9] rounded tangent: max FD-vs-jacfwd rel err = {worst9:.2e}")
    assert worst9 < 1e-5, (
        f"rounded tangent disagrees with finite differences ({worst9:.3e}) -- with a "
        "fixed-iteration local solve this is the check that catches an "
        "under-converged return, which stays invisible in the stress alone"
    )


def test_nonsingular_tangent():
    # ── 10. the point of the whole exercise: a non-singular tangent ─────────────
    # At the sharp vertex the return sets s = 0, so the deviatoric block of the
    # tangent collapses and the operator CG is handed goes singular. This is the
    # regression guard on that: past the vertex the sharp tangent's symmetric part
    # must lose positive definiteness and the rounded one must not.

    _VOIGT = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]


    def _min_eig_sym(C):
        M = np.array([[float(C[i, j, k, l])
                       * (np.sqrt(2.0) if x >= 3 else 1.0)
                       * (np.sqrt(2.0) if y >= 3 else 1.0)
                       for y, (k, l) in enumerate(_VOIGT)]
                      for x, (i, j) in enumerate(_VOIGT)])
        return float(np.linalg.eigvalsh(0.5 * (M + M.T)).min())


    # confined uniaxial tension (eps_22 = eps_33 = 0) drives the stress path almost
    # straight at the vertex: q/p = 0.475 here against 3 for the unconfined path.
    dp_s10 = DruckerPrager(E=1400.0, nu=0.39, sigma_y0=17.0, H=250.0, a_f=0.13, a_g=0.05)
    dp_h10 = DruckerPrager(E=1400.0, nu=0.39, sigma_y0=17.0, H=250.0, a_f=0.13, a_g=0.05,
                           a_tip=1.7)
    z10, a10 = jnp.zeros((3, 3)), jnp.array(0.0)
    sharp_min = rounded_min = None
    for e11 in (0.030, 0.045, 0.060):
        eps10 = jnp.zeros((3, 3)).at[0, 0].set(e11)
        ms = _min_eig_sym(dp_s10.stress_and_tangent(eps10, (z10, a10))[1])
        mh = _min_eig_sym(dp_h10.stress_and_tangent(eps10, (z10, a10))[1])
        sharp_min = ms if sharp_min is None else max(sharp_min, ms)
        rounded_min = mh if rounded_min is None else min(rounded_min, mh)
        print(f"[10] eps_11={e11:.3f}  min eig(sym C): sharp={ms:8.2f}  rounded={mh:8.2f}")
    assert sharp_min < 1e-6, (
        f"the sharp tangent did NOT go singular past the vertex (min eig {sharp_min:.3e}) "
        "-- check 10 no longer tests what it was written for"
    )
    assert rounded_min > 1.0, (
        f"the rounded tangent went singular too (min eig {rounded_min:.3e}) -- tip "
        "rounding is not buying the definiteness it exists to buy"
    )


def test_tabulated_hardening():
    # ── 11. tabulated hardening through the full return mapping ─────────────────
    # Checks 3/4 with sigma_y(alpha) piecewise linear instead of linear: every
    # returned state must still sit ON the yield surface, cone and apex alike,
    # and now the surface MOVES with alpha in a way no single H reproduces. The
    # states that matter most are the ones whose alpha crosses a breakpoint
    # within one return -- the whole reason the closed form does a segment
    # search rather than assuming alpha stays put.


    sig11, (epn11, aln11) = jax.jit(jax.vmap(dp_pw.stress))(eps11_b, (epp11_b, al11_b))
    assert bool(jnp.all(jnp.isfinite(sig11))) and bool(jnp.all(jnp.isfinite(epn11))), \
        "non-finite stress/state from the tabulated return"
    q11, p11 = _q_p(sig11)
    f11 = q11 + 3.0 * A_F * p11 - pw_law.sigma_y(aln11)
    plastic11 = (aln11 - al11_b) > 1e-14
    crossed11 = pw_law._segment_index(aln11) != pw_law._segment_index(al11_b)
    worst_f11 = float(jnp.max(jnp.abs(jnp.where(plastic11, f11, 0.0))))
    n_apex11 = int(jnp.sum(plastic11 & (q11 < 1e-9)))
    n_cone11 = int(jnp.sum(plastic11 & (q11 >= 1e-9)))
    n_cross11 = int(jnp.sum(plastic11 & crossed11))
    print(f"[11] tabulated: {n_cone11} cone, {n_apex11} apex, "
          f"{int(jnp.sum(~plastic11))} elastic ({n_cross11} crossing a breakpoint): "
          f"max|f| after return = {worst_f11:.2e} (sigma_y0 = {SY:g})")
    assert worst_f11 < 1e-8 * SY, f"tabulated return left f = {worst_f11:.3e} != 0"
    assert n_cone11 > 100 and n_apex11 > 10, (n_cone11, n_apex11)
    assert n_cross11 > 10, (
        f"only {n_cross11} states crossed a breakpoint -- check 11 is not exercising "
        "the segment search it exists to test"
    )


def test_tabulated_hardening_with_tip_rounding():
    # ── 12. tabulated hardening + tip rounding together ─────────────────────────
    # The one branch both features touch: the rounded return solves for q one
    # AFFINE SEGMENT at a time, so a table turns its single scalar solve into one
    # per segment plus a selection.

    dp_pw_h = DruckerPrager(E=E, nu=NU, hardening={"law": "piecewise_linear", "table": TABLE},
                            a_f=A_F, a_g=0.05, a_tip=0.1 * SY)
    stress12 = jax.jit(jax.vmap(dp_pw_h.stress))
    sig12, (epn12, aln12) = stress12(eps11_b, (epp11_b, al11_b))
    assert bool(jnp.all(jnp.isfinite(sig12))) and bool(jnp.all(jnp.isfinite(epn12)))
    q12, p12 = _q_p(sig12)
    f12 = jnp.sqrt(q12 ** 2 + dp_pw_h.a_tip ** 2) + 3.0 * A_F * p12 - pw_law.sigma_y(aln12)
    plastic12 = (aln12 - al11_b) > 1e-14
    worst_f12 = float(jnp.max(jnp.abs(jnp.where(plastic12, f12, 0.0))))
    ee12 = eps11_b - epp11_b
    st12 = (dp_pw_h.lam * jnp.trace(ee12, axis1=-2, axis2=-1)[:, None, None] * jnp.eye(3)
            + 2.0 * dp_pw_h.mu * ee12)
    worst_el12 = float(jnp.max(jnp.where(plastic12[:, None, None], 0.0, jnp.abs(sig12 - st12))))

    # Tangent vs central differences. States straddling a breakpoint are excluded
    # on purpose: sigma_y is only piecewise differentiable, so the tangent is
    # genuinely kinked there and a finite difference across the kink compares two
    # different slopes. That is the model, not an error -- inside a segment the
    # tangent must still be exact.
    seg12 = pw_law._segment_index(aln12)
    inside12 = (plastic12
                & (aln12 > pw_law._alpha_lo[seg12] + 5e-4)
                & (aln12 < pw_law._alpha_hi[seg12] - 5e-4))
    sel12 = np.flatnonzero(np.asarray(inside12))[:120]
    n_t12 = len(sel12)
    e_s, p_s, a_s = eps11_b[sel12], epp11_b[sel12], al11_b[sel12]
    C12 = jax.jit(jax.vmap(dp_pw_h.stress_and_tangent))(e_s, (p_s, a_s))[1]
    assert bool(jnp.all(jnp.isfinite(C12)))
    h12 = 1e-6
    worst_t12 = 0.0
    for i in range(3):
        for j in range(3):
            dE = jnp.zeros((3, 3)).at[i, j].add(h12)
            fd = (stress12(e_s + dE, (p_s, a_s))[0] - stress12(e_s - dE, (p_s, a_s))[0]) / (2.0 * h12)
            scale = jnp.maximum(jnp.max(jnp.abs(fd), axis=(1, 2)), 1.0)
            worst_t12 = max(worst_t12, float(jnp.max(
                jnp.max(jnp.abs(fd - C12[:, :, :, i, j]), axis=(1, 2)) / scale)))
    print(f"[12] tabulated + a_tip: {int(jnp.sum(plastic12))} plastic max|f|={worst_f12:.2e}, "
          f"elastic max|sigma - sigma_trial|={worst_el12:.2e}, "
          f"tangent FD rel err over {n_t12} in-segment states = {worst_t12:.2e}")
    assert worst_f12 < 1e-8 * SY, f"rounded tabulated return left f = {worst_f12:.3e} != 0"
    assert worst_el12 == 0.0, "elastic states are not exactly elastic under the rounded tabulated return"
    assert n_t12 > 20 and worst_t12 < 1e-6, (n_t12, worst_t12)


def test_response_follows_table():
    # ── 13. the response actually follows the table ─────────────────────────────
    # Checks 11/12 verify f = 0 against the law the model was given; this checks
    # the law is the one the config asked for. Drive one voxel up a monotone
    # uniaxial path and read the mobilized yield stress back off the returned
    # state: it must trace the tabulated curve -- through both slopes and onto
    # the plateau -- and must NOT trace the linear law the model used to have.

    dp_lin13 = DruckerPrager(E=E, nu=NU, sigma_y0=SY, H=700.0, a_f=A_F, a_g=0.05)
    step_pw, step_ln = jax.jit(dp_pw.stress), jax.jit(dp_lin13.stress)
    st_pw = (jnp.zeros((3, 3)), jnp.array(0.0))
    st_ln = (jnp.zeros((3, 3)), jnp.array(0.0))
    worst_13 = gap_13 = 0.0
    seen_plateau = False
    for k in range(1, 61):
        eps13 = jnp.zeros((3, 3)).at[0, 0].set(0.004 * k)
        sig_pw, st_pw = step_pw(eps13, st_pw)
        sig_ln, st_ln = step_ln(eps13, st_ln)
        al_pw = st_pw[1]
        if float(al_pw) <= 1e-14:
            continue
        q13, p13 = _q_p(sig_pw)
        mobilized = float(q13 + 3.0 * A_F * p13)          # = sigma_y(alpha) when f = 0
        worst_13 = max(worst_13, abs(mobilized - float(pw_law.sigma_y(al_pw))))
        if float(al_pw) > 0.08:
            seen_plateau = True
            assert abs(mobilized - 70.0) < 1e-6 * SY, (float(al_pw), mobilized)
        q_ln, p_ln = _q_p(sig_ln)
        gap_13 = max(gap_13, abs(mobilized - float(q_ln + 3.0 * A_F * p_ln)))
    print(f"[13] uniaxial sweep: max|mobilized - table sigma_y| = {worst_13:.2e}, "
          f"plateau reached = {seen_plateau}, max gap vs the linear law = {gap_13:.2f} MPa")
    assert worst_13 < 1e-8 * SY, worst_13
    assert seen_plateau, "the sweep never passed the last table point -- the plateau is untested"
    assert gap_13 > 1.0, (
        f"the tabulated and linear laws differ by only {gap_13:.3e} MPa over the sweep "
        "-- check 13 cannot tell them apart, so it is not testing the table"
    )


def test_unreachable_states_nan():
    # ── 14. unreachable states: NaN in stress, tangent AND state ────────────────
    # a_g = 0 with H = 0 caps sigma_y at SY, so trial states with
    # 3*A_F*p_trial > SY - a_tip have no admissible return. The expected mask is
    # computed here from p_trial = K*tr(eps), independently of the model's own.

    K14 = DruckerPrager(E=E, nu=NU, sigma_y0=SY, H=0.0, a_f=A_F, a_g=0.0).K
    n_bad14 = n_ok14 = 0
    for a_tip14 in (0.0, 0.1 * SY):
        dp14 = DruckerPrager(E=E, nu=NU, sigma_y0=SY, H=0.0, a_f=A_F, a_g=0.0, a_tip=a_tip14)
        e_lim = (SY - a_tip14) / (3.0 * A_F) / (3.0 * K14)   # hydrostatic strain at the limit
        dev14 = rng.normal(scale=0.005, size=(400, 3, 3))
        dev14 = 0.5 * (dev14 + np.transpose(dev14, (0, 2, 1)))
        dev14 -= np.trace(dev14, axis1=1, axis2=2)[:, None, None] / 3.0 * np.eye(3)
        eps14 = dev14 + rng.uniform(-0.5, 2.5, size=400)[:, None, None] * e_lim * np.eye(3)
        margin = SY - a_tip14 - 3.0 * A_F * K14 * np.trace(eps14, axis1=1, axis2=2)
        keep = np.abs(margin) > 1e-6 * SY          # off the boundary itself, where rounding decides
        eps14, bad = jnp.array(eps14[keep]), margin[keep] < 0.0
        m14 = int(keep.sum())
        sig14, C14, (ep14, al14) = jax.vmap(dp14.stress_and_tangent)(
            eps14, (jnp.zeros((m14, 3, 3)), jnp.zeros(m14)))
        for name, out in (("sigma", sig14), ("C_tan", C14), ("eps_p", ep14), ("alpha", al14)):
            flat = np.asarray(out).reshape(m14, -1)
            assert np.array_equal(np.all(np.isnan(flat), axis=1), bad), (
                f"a_tip={a_tip14}: {name} is not all-NaN exactly at the unreachable states")
            assert np.all(np.isfinite(flat[~bad])), (
                f"a_tip={a_tip14}: {name} is non-finite at a reachable state")
        n_bad14 += int(bad.sum())
        n_ok14 += int((~bad).sum())
    print(f"[14] {n_bad14} unreachable states all-NaN in sigma, C_tan, eps_p, alpha; "
          f"{n_ok14} reachable states all finite (sharp and rounded tip)")
    assert n_bad14 > 200 and n_ok14 > 200, (n_bad14, n_ok14)

    # What callers rely on: NaN in sigma makes solve_displacement_based_nonlinear
    # report failure, and the mask must not disturb a solve that stays reachable.
    lu14, st14 = assemble_local_update(
        [DruckerPrager(E=E, nu=NU, sigma_y0=SY, H=0.0, a_f=A_F, a_g=0.0),
         LinearElasticIsotropic(E=70.0e3, nu=0.20)], phase)
    e_lim = SY / (3.0 * A_F) / (3.0 * K14)
    for factor, expect in ((0.3, True), (2.0, False)):
        _, sig14, _, conv14, it14 = solve_displacement_based_nonlinear(
            n, xi_flat, factor * e_lim * jnp.eye(3), lu14, st14,
            toler_lin=1e-8, maxiter_lin=2000, toler_nr=1e-8, maxiter_nr=10)
        n_nan = int(jnp.sum(~jnp.all(jnp.isfinite(sig14), axis=(0, 1))))
        print(f"[14] hydrostatic load at {factor}x the limit: converged={conv14}  "
              f"n_iter={it14}  NaN voxels={n_nan}/{Nv}")
        assert conv14 == expect, f"{factor}x the limit: converged={conv14}, expected {expect}"
        assert (n_nan == 0) == expect


def test_smooth_hardening_law():
    # ── 15. a SMOOTH hardening law, with and without tip rounding ───────────────
    # The tip-rounded return used to decompose sigma_y into affine segments and
    # pre-select the one holding the root, so a law that is not piecewise affine
    # was rejected at construction. It now solves for the plastic multiplier
    # directly, where xi is explicit in the unknown and only sigma_y/dsigma_y are
    # ever evaluated -- so a smooth law is just another law. This is the
    # functionality that change bought, so it is asserted rather than assumed.
    #
    # Voce is the case that matters: it SATURATES, so (unlike linear hardening)
    # sigma_y_max is finite and the a_g = 0 / deep-tension limit _unreachable
    # guards is live for it, exactly as it is for a tabulated law's plateau.

    voce_law = build_hardening({"law": "voce", "sigma_y0": SY, "Q": 40.0, "b": 60.0})
    assert voce_law.affine_segments() is None, (
        "VoceHardening reports affine segments -- check 14 is then not testing the "
        "non-piecewise-affine path at all"
    )
    assert np.isclose(float(voce_law.sigma_y_max), SY + 40.0)

    worst_f15 = 0.0
    n_pl15 = 0
    for a_tip15 in (0.0, 0.1 * SY):
        for a_g15 in (A_F, 0.05, 0.0):
            dp15 = DruckerPrager(E=E, nu=NU, a_f=A_F, a_g=a_g15, a_tip=a_tip15,
                                 hardening=build_hardening(
                                     {"law": "voce", "sigma_y0": SY,
                                      "Q": 40.0, "b": 60.0}))
            eps15 = jnp.array(rng.normal(scale=0.015, size=(240, 3, 3)))
            eps15 = 0.5 * (eps15 + jnp.transpose(eps15, (0, 2, 1)))
            al15 = jnp.array(rng.uniform(0.0, 0.05, size=240))
            sig15, C15, (ep15, alnew15) = jax.vmap(dp15.stress_and_tangent)(
                eps15, (jnp.zeros((240, 3, 3)), al15))
            # Unreachable states are NaN by design (see DruckerPrager._unreachable);
            # exclude them, and require that the rest are genuinely finite.
            ok = jnp.all(jnp.isfinite(sig15), axis=(1, 2))
            plastic15 = ok & (alnew15 > al15 + 1e-12)
            n_pl15 += int(jnp.sum(plastic15))
            q15, p15 = _q_p(sig15)
            f15 = (jnp.sqrt(q15 ** 2 + a_tip15 ** 2) + 3.0 * A_F * p15
                   - voce_law.sigma_y(alnew15))
            worst_f15 = max(worst_f15, float(jnp.max(jnp.abs(
                jnp.where(plastic15, f15, 0.0)))))
            assert bool(jnp.all(jnp.isfinite(jnp.where(
                ok[:, None, None, None, None], C15, 0.0)))), (
                f"non-finite tangent at a_tip={a_tip15}, a_g={a_g15}")

    print(f"[15] smooth (Voce) law: {n_pl15} plastic states over sharp AND rounded "
          f"tips, max|f| = {worst_f15:.2e} (sigma_y0={SY:g})")
    assert n_pl15 > 400, (
        f"only {n_pl15} plastic states -- check 14 is barely exercising the return"
    )
    assert worst_f15 < 1e-6 * SY, worst_f15


def test_rereturn_is_noop():
    # ── 16. re-returning a converged state is a no-op (bug I7) ──────────────────
    # Fed its own converged state back (same strain; eps_p and alpha from the
    # first return), the trial state sits ON the surface (f_trial ~ 1e-14) and a
    # projection must leave it where it is. The tabulated + rounded-tip return
    # did not when alpha_prev was on the plateau: its segment pick compared two
    # equal numbers there, round-off chose the segment BELOW alpha_prev, and that
    # segment's extrapolation read the state as elastic (sim/sim/14_root_cause,
    # I7). jit + vmap on purpose: the other half of I7, a solve that bisected
    # away from a root it had already found, only appeared compiled.
    TABLE16 = [[0.0, SY], [0.03, SY + 0.03 * H]]         # linear to 3 %, then the tail
    laws16 = {
        "linear":            dict(sigma_y0=SY, H=H),
        "table, ideal tail": dict(hardening={"law": "piecewise_linear", "table": TABLE16}),
        "table, exp tail":   dict(hardening={"law": "piecewise_linear", "table": TABLE16,
                                             "tail": "exponential", "b": 30.0}),
    }
    rng16 = np.random.default_rng(16)
    M16 = 4000
    eps16 = jnp.array(rng16.normal(scale=.04, size=(M16, 3, 3)))
    eps16 = 0.5 * (eps16 + eps16.transpose(0, 2, 1))
    epp16 = jnp.array(rng16.normal(scale=.01, size=(M16, 3, 3)))
    epp16 = 0.5 * (epp16 + epp16.transpose(0, 2, 1))
    al16 = jnp.array(rng16.uniform(0.0, 0.12, size=M16))
    for name16, law16 in laws16.items():
        for a_tip16 in (0.0, 0.1 * SY):
            dp16 = DruckerPrager(E=E, nu=NU, a_f=A_F, a_g=0.05, a_tip=a_tip16, **law16)
            st16 = jax.jit(jax.vmap(dp16.stress))
            s1_16, (ep1_16, a1_16) = st16(eps16, (epp16, al16))
            s2_16, (ep2_16, a2_16) = st16(eps16, (ep1_16, a1_16))
            move16 = jnp.max(jnp.abs(s2_16 - s1_16), axis=(1, 2)) / (
                1.0 + jnp.max(jnp.abs(s1_16), axis=(1, 2)))
            q16, p16 = _q_p(s1_16)
            f16 = (jnp.sqrt(q16 ** 2 + a_tip16 ** 2) + 3.0 * A_F * p16
                   - dp16.hardening.sigma_y(a1_16))
            plastic16 = a1_16 > al16 + 1e-14
            worst_f16 = float(jnp.max(jnp.where(plastic16, jnp.abs(f16), 0.0)))
            n_tail16 = int(jnp.sum(a1_16 > 0.03))
            print(f"[16] {name16:17s} a_tip={a_tip16:3.1f}: {int(plastic16.sum())} plastic, "
                  f"{n_tail16} past alpha=0.03; re-return max rel move "
                  f"{float(move16.max()):.1e}, max|dalpha| {float(jnp.max(jnp.abs(a2_16 - a1_16))):.1e}, "
                  f"max|f| {worst_f16:.1e}")
            assert bool(jnp.all(jnp.isfinite(s1_16))), name16
            assert n_tail16 > 500, (name16, n_tail16)
            # 1e-8, not round-off: re-returning a SHARP-apex state (s = 0) sees
            # q_trial = sqrt(1.5*_EPS_TINY) ~ 1e-6 MPa from the sqrt guard rather
            # than 0, and moves by ~1e-9. The I7 failures this guards against
            # moved by 1e-4 to 1e16.
            assert float(move16.max()) < 1e-8, (name16, a_tip16, float(move16.max()))
            assert worst_f16 < 1e-8 * SY, (name16, a_tip16, worst_f16)

    # The exponential tail's consistent tangent, on states that stay inside the
    # tail for the whole return (the default Q makes alpha_t slope-continuous, so
    # a straddling state would pass too, but keep the test about the tail).
    dp16x = DruckerPrager(E=E, nu=NU, a_f=A_F, a_g=0.05, a_tip=0.1 * SY,
                          **laws16["table, exp tail"])
    st16x = jax.jit(jax.vmap(dp16x.stress))
    s16x, (_, a16x) = st16x(eps16, (epp16, al16))
    sel16 = np.flatnonzero(np.asarray((al16 > 0.035) & (a16x > al16 + 1e-6)))[:80]
    e_s16, p_s16, a_s16 = eps16[sel16], epp16[sel16], al16[sel16]
    C16 = jax.jit(jax.vmap(dp16x.stress_and_tangent))(e_s16, (p_s16, a_s16))[1]
    worst_t16 = 0.0
    for i in range(3):
        for j in range(3):
            dE = jnp.zeros((3, 3)).at[i, j].add(1e-6)
            fd = (st16x(e_s16 + dE, (p_s16, a_s16))[0] - st16x(e_s16 - dE, (p_s16, a_s16))[0]) / 2e-6
            scale = jnp.maximum(jnp.max(jnp.abs(fd), axis=(1, 2)), 1.0)
            worst_t16 = max(worst_t16, float(jnp.max(
                jnp.max(jnp.abs(fd - C16[:, :, :, i, j]), axis=(1, 2)) / scale)))
    print(f"[16] exp tail + a_tip: tangent FD rel err over {len(sel16)} in-tail states = {worst_t16:.2e}")
    assert len(sel16) > 40 and worst_t16 < 1e-6, (len(sel16), worst_t16)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
