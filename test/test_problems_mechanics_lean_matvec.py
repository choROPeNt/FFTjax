"""
The lean matvec of the Newton correction (problems.mechanics.build_newton_kernels,
matvec="lean": real FFTs, 6 Mandel components, (6, 6, Nv) tangent) against the
full one (complex FFTs, (3, 3) fields, (3, 3, 3, 3, Nv) tangent).

They are meant to be the SAME linear maps, so every comparison here is to
round-off, not to a solver tolerance:

1. operators.mandel: round trips, a : b = a6 . b6, (C : eps)6 = C66 @ eps6 for
   a tangent with the minor symmetries and NO major symmetry; a tensor without
   the right minor symmetry still acts correctly on a symmetric strain.
2. A_op and M, lean against full, on the same packed vectors: relative
   difference <= 1e-12 per block. Grids with odd, even and mixed axis lengths,
   a single layer (n_z = 1) and n_z = 2; random non-symmetric tangent fields;
   with and without the mixed-BC block (five masks); preconditioner reference
   given and derived from the tangent.
3. The same on the tangent of a damaged, plastically loaded Drucker-Prager
   matrix with elastic fibres (non-associated: no major symmetry; voxels at
   the damage cap).
4. Definiteness of the lean pair on an elastic field: x.Ax < 0 and x.Mx > 0 in
   the displacement block, the macroscopic block and mixtures; both symmetric.
5. The compiled kernels: the lean ``residual`` returns the Mandel tangent of
   the full one's, everything else identical; ``correction`` agrees to the CG
   tolerance; a Newton solve with either takes the same iterations and gives
   the same strain.
6. matvec is validated.
7. matvec="fourier" (the Krylov unknown in Fourier space): the map to the
   spectral vector is an isometry with its inverse as adjoint, for odd, even
   and single-layer grids; the spectral pair is the lean pair seen through it
   (A_hat T = T A, M_hat T = T M, to round-off); on the WHOLE spectral space,
   also off the image of T, A_hat is symmetric negative semidefinite and
   M_hat symmetric positive definite.
8. The compiled fourier kernels against the lean ones: the same residual, the
   correction to the CG tolerance, a Newton solve with the same iterations
   and the same strain. A CG run on the stored pair stops after the same
   number of iterations with either.

Run from the repo root: JAX_PLATFORMS=cpu .venv/bin/python test/test_problems_mechanics_lean_matvec.py
"""

import sys
sys.path.insert(0, "src")

import utils.precision  # noqa: F401

import jax
import jax.numpy as jnp
import numpy as np

from materialmodels.assembly import assemble_C_field, assemble_inelastic_pff_local_update
from materialmodels.phasefield.drucker_prager import PhaseFieldDruckerPrager
from materialmodels.phasefield.isotropic import PhaseFieldIsotropic
from operators.green import build_freq_grid, nyquist_safe_xi
from operators.mandel import (
    mandel_to_sym, mandel_to_tangent, sym_to_mandel, tangent_to_mandel,
)
from problems.mechanics import build_newton_kernels, solve_displacement_based_nonlinear
from problems.utils.loadcases import free_surface_control
from solvers.elliptic.vector.mixed_bc import _active_pairs

TOL = 1e-12
rng = np.random.default_rng(7)


def minor_symmetric(C):
    """Average over (i,j)<->(j,i) and (k,l)<->(l,k); the major symmetry is left as it is."""
    C = 0.5 * (C + np.swapaxes(C, 0, 1))
    return 0.5 * (C + np.swapaxes(C, 2, 3))


def iso(lam, mu):
    d = np.eye(3)
    return (lam * np.einsum("ij,kl->ijkl", d, d)
            + mu * (np.einsum("ik,jl->ijkl", d, d) + np.einsum("il,jk->ijkl", d, d)))


def random_tangent(Nv):
    """Positive definite isotropic part with a contrast of 50 between voxels,
    plus a minor-symmetric perturbation that is NOT major-symmetric."""
    mu = 10.0 ** rng.uniform(0.0, 1.7, Nv)
    C = iso(1.0, 1.0)[..., None] * mu
    return jnp.asarray(C + 0.3 * mu * minor_symmetric(rng.standard_normal((3, 3, 3, 3, Nv))))


def rel(a, b):
    return float(jnp.linalg.norm(a - b) / (jnp.linalg.norm(b) + 1e-300))


def block_diff(y_lean, y_full, Nv):
    """Relative difference of the displacement block and of the macroscopic
    block separately: the second is a handful of voxel SUMS and would be
    invisible, or dominate, in a norm over the packed vector."""
    d_du = rel(y_lean[:3 * Nv], y_full[:3 * Nv])
    d_sv = rel(y_lean[3 * Nv:], y_full[3 * Nv:]) if y_full.shape[0] > 3 * Nv else 0.0
    return max(d_du, d_sv)


MASKS = (
    ((0, 0, 0), (0, 0, 0), (0, 0, 0)),          # pure strain: no macroscopic block
    free_surface_control(0, 0),                 # production: X tension, everything else free
    free_surface_control(2, 2),
    free_surface_control(0, 2),                 # a driven shear
    ((1, 1, 1), (1, 1, 1), (1, 1, 1)),          # all six stress-controlled
)


def dummy_update(eps_field, state):
    raise AssertionError("linear_system must not call local_update")


def compare_systems(n, L, C_tan, masks, label):
    """max relative lean-vs-full difference of A_op and of M over masks, both
    preconditioner references and three vectors each."""
    Nv = int(np.prod(n))
    iq = 1j * nyquist_safe_xi(build_freq_grid(n, L), n)
    C0_given = jnp.asarray(iso(2.0, 5.0))
    worst = {"A": 0.0, "M": 0.0}
    for mask in masks:
        K = len(_active_pairs(mask))
        k_full = build_newton_kernels(n, dummy_update, control=mask, matvec="full")
        k_lean = build_newton_kernels(n, dummy_update, control=mask, matvec="lean")
        assert (k_full.matvec, k_lean.matvec) == ("full", "lean")
        for C0 in (None, C0_given):
            A_f, M_f = k_full.linear_system(C_tan, iq, C0)
            A_l, M_l = k_lean.linear_system(C_tan, iq, C0)
            # the lean system takes the Mandel tangent as well (what residual hands over)
            A_l6, _ = k_lean.linear_system(tangent_to_mandel(C_tan), iq, C0)
            du = rng.standard_normal((3, Nv))
            sv = rng.standard_normal(K)
            xs = [np.concatenate([du.ravel(), sv]),
                  np.concatenate([du.ravel(), np.zeros(K)]),
                  np.concatenate([np.zeros(3 * Nv), sv]) if K else None]
            for x in xs:
                if x is None:
                    continue
                x = jnp.asarray(x)
                yA = A_f(x)
                worst["A"] = max(worst["A"], block_diff(A_l(x), yA, Nv), block_diff(A_l6(x), yA, Nv))
                worst["M"] = max(worst["M"], block_diff(M_l(x), M_f(x), Nv))
    print(f"    {label:34s} A_op {worst['A']:.1e}   M {worst['M']:.1e}")
    return worst


# ── 1. Mandel form ───────────────────────────────────────────────────────────

a = rng.standard_normal((3, 3, 11)); a = jnp.asarray(a + np.swapaxes(a, 0, 1))
b = rng.standard_normal((3, 3, 11)); b = jnp.asarray(b + np.swapaxes(b, 0, 1))
C4 = jnp.asarray(minor_symmetric(rng.standard_normal((3, 3, 3, 3, 11))))
assert float(jnp.max(jnp.abs(C4 - jnp.transpose(C4, (2, 3, 0, 1, 4))))) > 0.1, "the probe must lack major symmetry"
a6, b6, C66 = sym_to_mandel(a), sym_to_mandel(b), tangent_to_mandel(C4)
e1 = {
    "sym round trip":     rel(mandel_to_sym(a6), a),
    "tangent round trip": rel(mandel_to_tangent(C66), C4),
    "a:b = a6.b6":        rel(jnp.einsum("am,am->m", a6, b6), jnp.einsum("ijm,ijm->m", a, b)),
    "(C:eps)6 = C66 eps6": rel(jnp.einsum("abm,bm->am", C66, a6),
                               sym_to_mandel(jnp.einsum("ijklm,klm->ijm", C4, a))),
}
# A tangent taken with respect to a strain that was NOT symmetrized first
# (delta_ik delta_jl instead of the symmetric identity) has no right minor
# symmetry. On a symmetric strain it acts as its (k,l)-symmetric part does;
# tangent_to_mandel must give exactly that, not pick one of the two entries.
C_raw = jnp.asarray(np.einsum("ik,jl->ijkl", np.eye(3), np.eye(3))[..., None] * np.ones(11))
e1["no right minor symmetry"] = rel(jnp.einsum("abm,bm->am", tangent_to_mandel(C_raw), a6), a6)
print("[1] Mandel form: " + "  ".join(f"{k} {v:.1e}" for k, v in e1.items()))
assert max(e1.values()) < 1e-14, e1
print("[1] PASSED")

# ── 2. A_op and M, lean against full, random tangents ────────────────────────

GRIDS = (
    ((8, 8, 8),  (1.0, 1.0, 1.0)),     # even
    ((7, 5, 9),  (1.0, 0.7, 1.3)),     # odd
    ((6, 7, 8),  (0.9, 1.0, 1.1)),     # mixed, last axis even
    ((8, 6, 5),  (1.0, 1.0, 0.6)),     # mixed, last axis odd
    ((12, 10, 1), (1.2, 1.0, 0.1)),    # one layer: the 2D configs
    ((9, 8, 1),  (0.9, 0.8, 0.1)),
    ((6, 6, 2),  (1.0, 1.0, 0.3)),     # last axis = its own Nyquist pair
)
print("[2] lean vs full, random non-symmetric tangent, relative difference:")
worst2 = 0.0
for n, L in GRIDS:
    w = compare_systems(n, L, random_tangent(int(np.prod(n))), MASKS, f"n = {n}")
    worst2 = max(worst2, w["A"], w["M"])
assert worst2 <= TOL, f"lean and full matvec differ by {worst2:.2e} > {TOL:.0e}"
print(f"[2] PASSED  (max {worst2:.1e})")

# ── 3. the same on a damaged plastic state ───────────────────────────────────

MAT = dict(E=1400.0, nu=0.39, sigma_y0=17.0, H=250.0, a_f=0.13, a_g=0.05, a_tip=5.61,
           Gc=0.0276712, sigma_crit=22.0, beta_p=3.0, k_res=1e-6)
matrix = PhaseFieldDruckerPrager(**MAT)
fibre = PhaseFieldIsotropic(E=70000.0, nu=0.2, Gc=2.76712, k_res=1e-6)


def damaged_plastic_state(n):
    """Tangent of a fibre/matrix cell under a strain well past yield (tension
    and compression both present), with a damage field that reaches the cap
    0.975 in a band of matrix voxels."""
    Nv = int(np.prod(n))
    idx = np.indices(n)
    c0, c1 = (n[0] - 1) / 2.0, (n[1] - 1) / 2.0
    phase_np = (((idx[0] - c0) ** 2 + (idx[1] - c1) ** 2) <= (0.3 * min(n[0], n[1])) ** 2).astype(int).ravel()
    phase = jnp.asarray(phase_np)
    update, _, state0 = assemble_inelastic_pff_local_update([matrix, fibre], phase)
    eps_mean = np.diag([0.03, -0.012, -0.01])
    eps = eps_mean[..., None] + 0.02 * rng.standard_normal((3, 3, Nv))
    eps = 0.5 * (eps + np.swapaxes(eps, 0, 1))
    d = rng.uniform(0.0, 0.9, Nv)
    d[(idx[0] == 0).ravel() & (phase_np == 0)] = 0.975
    sigma, C_tan, state = jax.jit(update)(jnp.asarray(eps), jnp.asarray(d), state0)
    return phase, update, state0, jnp.asarray(eps), jnp.asarray(d), sigma, C_tan, state


print("[3] lean vs full, damaged Drucker-Prager state, relative difference:")
worst3 = 0.0
for n, L in (((8, 8, 6), (0.1, 0.1, 0.075)), ((9, 7, 5), (0.09, 0.07, 0.05)), ((10, 10, 1), (0.1, 0.1, 0.01))):
    phase, update, state0, eps, d, sigma, C_tan, state = damaged_plastic_state(n)
    Nv = int(np.prod(n))
    n_plastic = int(jnp.sum(state[1] > 0.0))
    n_cap = int(jnp.sum(d >= 0.975))
    major = float(jnp.linalg.norm(C_tan - jnp.transpose(C_tan, (2, 3, 0, 1, 4))) / jnp.linalg.norm(C_tan))
    minor = float(max(jnp.linalg.norm(C_tan - jnp.transpose(C_tan, (1, 0, 2, 3, 4))),
                      jnp.linalg.norm(C_tan - jnp.transpose(C_tan, (0, 1, 3, 2, 4)))) / jnp.linalg.norm(C_tan))
    assert n_plastic > 0.2 * Nv and n_cap > 0, "the state must be plastic and capped, or this check is vacuous"
    assert major > 1e-3, "the Drucker-Prager tangent must lack major symmetry here, or this check is vacuous"
    assert minor < 1e-14, f"the material tangent lost a minor symmetry: {minor:.1e}"
    w = compare_systems(n, L, C_tan, MASKS[:3],
                        f"n = {n}: {n_plastic} plastic, {n_cap} capped")
    print(f"      major asymmetry {major:.1e}, minor {minor:.1e}")
    worst3 = max(worst3, w["A"], w["M"])
assert worst3 <= TOL, f"lean and full matvec differ by {worst3:.2e} > {TOL:.0e}"
print(f"[3] PASSED  (max {worst3:.1e})")

# ── 4. definiteness and symmetry of the lean pair ────────────────────────────

n4, L4 = (8, 6, 5), (1.0, 0.8, 0.6)
Nv4 = int(np.prod(n4))
ix = np.indices(n4)
phase4 = jnp.asarray((((ix[0] + ix[1]) % 4) < 2).astype(int).ravel())
C_el4 = assemble_C_field([matrix, fibre], phase4)
iq4 = 1j * nyquist_safe_xi(build_freq_grid(n4, L4), n4)
worst4 = {"A": -np.inf, "M": np.inf, "sym": 0.0}
for mask in MASKS[1:]:
    K = len(_active_pairs(mask))
    kern = build_newton_kernels(n4, dummy_update, control=mask, matvec="lean")
    for C0 in (None, jnp.mean(C_el4, axis=-1)):
        A_op, M = kern.linear_system(C_el4, iq4, C0)
        du = rng.standard_normal((3, Nv4)); du -= du.mean(axis=1, keepdims=True)
        sv = rng.standard_normal(K)
        x_du = jnp.asarray(np.concatenate([du.ravel(), np.zeros(K)]))
        x_sv = jnp.asarray(np.concatenate([np.zeros(3 * Nv4), sv]))
        xs = [x_du, x_sv] + [x_du + 10.0 ** e * x_sv for e in (-4, -2, 0, 2, 4, 6)]
        for x in xs:
            xAx, xMx = float(jnp.vdot(x, A_op(x))), float(jnp.vdot(x, M(x)))
            worst4["A"] = max(worst4["A"], xAx / float(jnp.vdot(x, x)))
            worst4["M"] = min(worst4["M"], xMx)
            assert xAx < 0.0, f"{mask}: the lean operator is not negative: x.Ax = {xAx:.3e}"
            assert xMx > 0.0, f"{mask}: the lean preconditioner is not positive definite: x.Mx = {xMx:.3e}"
        u, v = xs[4], jnp.asarray(rng.standard_normal(3 * Nv4 + K))
        for op in (A_op, M):
            asym = abs(float(jnp.vdot(u, op(v)) - jnp.vdot(v, op(u))))
            worst4["sym"] = max(worst4["sym"], asym / (float(jnp.linalg.norm(u)) * float(jnp.linalg.norm(op(v)))))
print(f"[4] lean pair on an elastic field: max x.Ax/x.x = {worst4['A']:.3e} (< 0)  "
      f"min x.Mx = {worst4['M']:.3e} (> 0)  asymmetry = {worst4['sym']:.1e}")
assert worst4["sym"] < 1e-10, "the lean operator and preconditioner must be symmetric for a symmetric tangent"
print("[4] PASSED")

# ── 5. the compiled kernels, and a Newton solve ──────────────────────────────

n5, L5 = (8, 8, 6), (0.1, 0.1, 0.075)
Nv5 = int(np.prod(n5))
phase5, update5, state0_5, eps5, d5, _, C_tan5, _ = damaged_plastic_state(n5)
xi5 = build_freq_grid(n5, L5)
iq5 = 1j * nyquist_safe_xi(xi5, n5)
control5 = free_surface_control(0, 0)


def local_update5(eps_field, state, d_field):
    return update5(eps_field, d_field, state)


kern = {mv: build_newton_kernels(n5, local_update5, control=control5, maxiter_lin=4000, matvec=mv)
        for mv in ("full", "lean")}
default = build_newton_kernels(n5, local_update5, control=control5, maxiter_lin=4000)
assert default.matvec == "fourier", f"the default on one device must be fourier, got {default.matvec!r}"
C0_5 = jnp.mean(assemble_C_field([matrix, fibre], phase5), axis=-1)
goal = jnp.zeros((3, 3))
out = {mv: kern[mv].residual(eps5, state0_5, (d5,), iq5, goal) for mv in kern}
sig_f, C_f, st_f, rdiv_f, rex_f, rn_f, ref_f = out["full"]
sig_l, C_l, st_l, rdiv_l, rex_l, rn_l, ref_l = out["lean"]
assert C_f.shape == (3, 3, 3, 3, Nv5) and C_l.shape == (6, 6, Nv5)
e5 = {"tangent": rel(C_l, tangent_to_mandel(C_f)), "sigma": rel(sig_l, sig_f),
      "residual_div": rel(rdiv_l, rdiv_f), "residual_extra": rel(rex_l, rex_f),
      "norm": abs(float(rn_l) - float(rn_f)) / float(rn_f)}
print("[5] residual, lean vs full: " + "  ".join(f"{k} {v:.1e}" for k, v in e5.items()))
assert max(e5.values()) <= 1e-13, e5

toler_lin = 1e-11
cor = {mv: kern[mv].correction(out[mv][1], out[mv][3], out[mv][4], iq5, C0_5, toler_lin) for mv in kern}
for mv in kern:
    assert bool(cor[mv][2]), f"{mv}: CG did not converge to {toler_lin:.0e} (relres {float(cor[mv][3]):.1e})"
e5c = {"delta_update": rel(cor["lean"][0], cor["full"][0]), "sv": rel(cor["lean"][1], cor["full"][1])}
print(f"    correction at toler_lin {toler_lin:.0e}: " + "  ".join(f"{k} {v:.1e}" for k, v in e5c.items()))
assert max(e5c.values()) < 1e-7, f"the corrections differ by more than the CG tolerance allows: {e5c}"

# X tension to 2 % with every other macroscopic stress free, from the virgin
# state: most of the matrix yields. Damage: a smooth field up to 0.5 in the
# matrix and a patch of voxels at the cap.
eps_bar5 = jnp.zeros((3, 3)).at[0, 0].set(0.02)
ix5 = np.indices(n5)
matrix5 = np.asarray(phase5) == 0
d_np = np.where(matrix5, 0.5 * np.cos(np.pi * ix5[0].ravel() / n5[0]) ** 2, 0.0)
d_np[(ix5[0] == 0).ravel() & (ix5[2] < 3).ravel() & matrix5] = 0.975
d_solve = jnp.asarray(d_np)
res = {}
for mv in kern:
    res[mv] = solve_displacement_based_nonlinear(
        n5, xi5, eps_bar5, local_update5, state0_5, toler_lin=1e-8, maxiter_lin=4000,
        toler_nr=1e-9, maxiter_nr=40, C0=C0_5, control=control5, stress_goal=goal,
        line_search=4, local_args=(d_solve,), kernels=kern[mv], return_residual=True)
(eps_f, sigma_f, st_f, conv_f, it_f, r_f), (eps_l, sigma_l, _, conv_l, it_l, r_l) = res["full"], res["lean"]
assert int(jnp.sum(st_f[1] > 0.0)) > 0.3 * Nv5, "the solve must be plastic, or this check is vacuous"
e5s = {"eps": rel(eps_l, eps_f), "sigma": rel(sigma_l, sigma_f)}
print(f"    Newton solve: full {it_f} iterations (res {r_f:.1e}), lean {it_l} (res {r_l:.1e}); "
      + "  ".join(f"{k} {v:.1e}" for k, v in e5s.items())
      + f"; sigma_xx {float(jnp.mean(sigma_f[0, 0])):.4f} / {float(jnp.mean(sigma_l[0, 0])):.4f}")
assert conv_f and conv_l, "the Newton solve did not converge"
assert it_f == it_l, f"different Newton iteration counts: full {it_f}, lean {it_l}"
assert max(e5s.values()) < 1e-7, f"the Newton solutions differ: {e5s}"
print("[5] PASSED")

# ── 6. matvec is validated ───────────────────────────────────────────────────

try:
    build_newton_kernels(n5, local_update5, matvec="half")
except ValueError:
    pass
else:
    raise AssertionError("an unknown matvec was accepted")
print("[6] PASSED")

# ── 7. the fourier system is the lean one seen through an isometry ───────────


def cg_iterations(A, M, b, tol, maxiter):
    """Preconditioned CG as jax.scipy.sparse.linalg.cg runs it (recursive
    residual, stop at |r| <= tol |b|), returning the iteration count."""
    atol2 = tol * tol * jnp.vdot(b, b)

    def cond(v):
        _, r, _, _, k = v
        return (jnp.vdot(r, r) > atol2) & (k < maxiter)

    def body(v):
        x, r, gamma, p, k = v
        Ap = A(p)
        alpha = gamma / jnp.vdot(p, Ap)
        x, r = x + alpha * p, r - alpha * Ap
        z = M(r)
        gamma_new = jnp.vdot(r, z)
        return x, r, gamma_new, z + (gamma_new / gamma) * p, k + 1

    z0 = M(b)
    x, _, _, _, k = jax.lax.while_loop(cond, body, (jnp.zeros_like(b), b, jnp.vdot(b, z0), z0, 0))
    return x, int(k)


print("[7] fourier vs lean, relative difference:")
worst7 = {"isometry": 0.0, "round trip": 0.0, "A": 0.0, "M": 0.0, "sym": 0.0, "A max": -np.inf, "M min": np.inf}
for n, L in GRIDS:
    Nv = int(np.prod(n))
    iq = 1j * nyquist_safe_xi(build_freq_grid(n, L), n)
    C_rand = random_tangent(Nv)
    ix = np.indices(n)
    C_el = assemble_C_field([matrix, fibre], jnp.asarray((((ix[0] + ix[1]) % 4) < 2).astype(int).ravel()))
    w = {"isometry": 0.0, "round trip": 0.0, "A": 0.0, "M": 0.0, "sym": 0.0}
    for mask in MASKS:
        K = len(_active_pairs(mask))
        k_lean = build_newton_kernels(n, dummy_update, control=mask, matvec="lean")
        k_four = build_newton_kernels(n, dummy_update, control=mask, matvec="fourier")
        assert k_four.matvec == "fourier" and k_lean.spectral_system is None
        T, Tt = k_four.to_spectral, k_four.from_spectral
        x = jnp.asarray(rng.standard_normal(3 * Nv + K))
        x2 = jnp.asarray(rng.standard_normal(3 * Nv + K))
        y, y2 = T(x), T(x2)
        assert y.dtype == x.dtype and y.shape == (6 * n[0] * n[1] * (n[2] // 2 + 1) + K,)
        w["isometry"] = max(w["isometry"], abs(float(jnp.vdot(y, y2) - jnp.vdot(x, x2))) / float(jnp.linalg.norm(x) * jnp.linalg.norm(x2)),
                            abs(float(jnp.vdot(y, y) - jnp.vdot(x, x))) / float(jnp.vdot(x, x)))
        w["round trip"] = max(w["round trip"], rel(Tt(y), x))
        # adjoint = inverse, on ANY spectral vector: <T x, v> = <x, T^T v>
        v = jnp.asarray(rng.standard_normal(y.shape[0]))
        w["isometry"] = max(w["isometry"], abs(float(jnp.vdot(y, v) - jnp.vdot(x, Tt(v)))) / float(jnp.linalg.norm(x) * jnp.linalg.norm(v)))
        for C0 in (None, jnp.asarray(iso(2.0, 5.0))):
            A_l, M_l = k_lean.linear_system(C_rand, iq, C0)
            A_h, M_h = k_four.spectral_system(C_rand, iq, C0)
            A_r, M_r = k_four.linear_system(C_rand, iq, C0)       # the real pair of the fourier kernels = lean's
            w["A"] = max(w["A"], block_diff(Tt(A_h(y)), A_l(x), Nv), rel(A_h(y), T(A_l(x))), block_diff(A_r(x), A_l(x), Nv))
            w["M"] = max(w["M"], block_diff(Tt(M_h(y)), M_l(x), Nv), rel(M_h(y), T(M_l(x))), block_diff(M_r(x), M_l(x), Nv))
        # symmetry and definiteness on the whole spectral space (elastic tangent)
        A_h, M_h = k_four.spectral_system(C_el, iq, jnp.mean(C_el, axis=-1))
        u = jnp.asarray(rng.standard_normal(y.shape[0]))
        for op in (A_h, M_h):
            w["sym"] = max(w["sym"], abs(float(jnp.vdot(u, op(v)) - jnp.vdot(v, op(u)))) / (float(jnp.linalg.norm(u)) * float(jnp.linalg.norm(op(v)))))
        zs = [u, v, y]
        if K:                                   # the macroscopic block on its own
            zs.append(T(jnp.asarray(np.concatenate([np.zeros(3 * Nv), rng.standard_normal(K)]))))
        for z in zs:
            zAz, zMz = float(jnp.vdot(z, A_h(z))), float(jnp.vdot(z, M_h(z)))
            worst7["A max"] = max(worst7["A max"], zAz / float(jnp.vdot(z, z)))
            worst7["M min"] = min(worst7["M min"], zMz)
            assert zAz <= 1e-10 * float(jnp.linalg.norm(z) * jnp.linalg.norm(A_h(z))), f"{n} {mask}: z.A_hat z = {zAz:.3e} > 0"
            assert zMz > 0.0, f"{n} {mask}: z.M_hat z = {zMz:.3e}"
    print(f"    n = {str(n):12s} isometry {w['isometry']:.1e}  round trip {w['round trip']:.1e}  A {w['A']:.1e}  M {w['M']:.1e}  asymmetry {w['sym']:.1e}")
    for k in w:
        worst7[k] = max(worst7[k], w[k])
print(f"    whole spectral space: max z.A_hat z / z.z = {worst7['A max']:.3e} (<= 0)   min z.M_hat z = {worst7['M min']:.3e} (> 0)")
assert max(worst7[k] for k in ("isometry", "round trip", "A", "M")) <= TOL, worst7
assert worst7["sym"] < 1e-10, "the spectral pair must be symmetric for a symmetric tangent"
print("[7] PASSED")

# ── 8. the compiled fourier kernels, a Newton solve, CG iteration counts ─────

kern["fourier"] = build_newton_kernels(n5, local_update5, control=control5, maxiter_lin=4000, matvec="fourier")
out_h = kern["fourier"].residual(eps5, state0_5, (d5,), iq5, goal)
e8 = {"tangent": rel(out_h[1], out["lean"][1]), "residual_div": rel(out_h[3], out["lean"][3]),
      "residual_extra": rel(out_h[4], out["lean"][4])}
assert max(e8.values()) == 0.0, f"the fourier residual must be the lean one: {e8}"
cor_h = kern["fourier"].correction(out_h[1], out_h[3], out_h[4], iq5, C0_5, toler_lin)
assert bool(cor_h[2]), f"fourier: CG did not converge to {toler_lin:.0e} (relres {float(cor_h[3]):.1e})"
e8c = {"delta_update": rel(cor_h[0], cor["lean"][0]), "sv": rel(cor_h[1], cor["lean"][1])}
print(f"[8] correction at toler_lin {toler_lin:.0e}, fourier vs lean: " + "  ".join(f"{k} {v:.1e}" for k, v in e8c.items())
      + f"   relres {float(cor_h[3]):.1e} / {float(cor['lean'][3]):.1e}")
assert max(e8c.values()) < 1e-7, f"the corrections differ by more than the CG tolerance allows: {e8c}"

# iteration counts of CG on the two pairs, same right-hand side seen through T
A_l, M_l = (jax.jit(f) for f in kern["lean"].linear_system(out["lean"][1], iq5, C0_5))
A_h, M_h = (jax.jit(f) for f in kern["fourier"].spectral_system(out_h[1], iq5, C0_5))
b_real = jnp.concatenate([(-out["lean"][3]).reshape(-1), out["lean"][4]])
b_spec = kern["fourier"].to_spectral(b_real)
its = {}
for tol in (1e-3, 1e-7, 1e-10):
    x_l, k_l = cg_iterations(A_l, M_l, b_real, tol, 4000)
    x_h, k_h = cg_iterations(A_h, M_h, b_spec, tol, 4000)
    its[tol] = (k_l, k_h)
    assert abs(k_l - k_h) <= 1, f"CG to {tol:.0e}: {k_l} iterations on the lean pair, {k_h} on the fourier pair"
print("    CG iterations lean / fourier: " + "   ".join(f"to {t:.0e}: {a} / {b}" for t, (a, b) in its.items()))

res["fourier"] = solve_displacement_based_nonlinear(
    n5, xi5, eps_bar5, local_update5, state0_5, toler_lin=1e-8, maxiter_lin=4000,
    toler_nr=1e-9, maxiter_nr=40, C0=C0_5, control=control5, stress_goal=goal,
    line_search=4, local_args=(d_solve,), kernels=kern["fourier"], return_residual=True)
eps_h, sigma_h, _, conv_h, it_h, r_h = res["fourier"]
e8s = {"eps": rel(eps_h, eps_l), "sigma": rel(sigma_h, sigma_l)}
print(f"    Newton solve: lean {it_l} iterations (res {r_l:.1e}), fourier {it_h} (res {r_h:.1e}); "
      + "  ".join(f"{k} {v:.1e}" for k, v in e8s.items()))
assert conv_h and it_h == it_l, f"fourier: converged {conv_h}, {it_h} iterations against lean's {it_l}"
assert max(e8s.values()) < 1e-7, f"the Newton solutions differ: {e8s}"
for solver in ("cg_best", "gmres"):
    k_s = {mv: build_newton_kernels(n5, local_update5, control=control5, maxiter_lin=4000, matvec=mv,
                                    linear_solver=solver) for mv in ("lean", "fourier")}
    c_s = {mv: k_s[mv].correction(out[("lean")][1], out["lean"][3], out["lean"][4], iq5, C0_5, 1e-9) for mv in k_s}
    d = rel(c_s["fourier"][0], c_s["lean"][0])
    print(f"    linear_solver={solver}: fourier vs lean correction {d:.1e}  (relres {float(c_s['fourier'][3]):.1e} / {float(c_s['lean'][3]):.1e})")
    assert d < 1e-6, f"{solver}: fourier and lean corrections differ by {d:.1e}"
print("[8] PASSED")
print("ALL PASSED")
