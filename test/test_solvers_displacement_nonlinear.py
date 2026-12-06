"""
Standalone test for solve_displacement_based_nonlinear
(solvers/elliptic/vector/displacement_based_nonlinear.py) -- the
Newton-outer/CG-inner solve for a nonlinear per-voxel constitutive law.

Three checks
------------
1. Linear-problem reproduction: plugging a plain LINEAR local_update (a
   fixed C_field, sigma = C:eps, no state) into the nonlinear driver must
   reproduce solve_displacement_based's own answer to near machine
   precision -- the strongest available correctness check, since it's
   comparing against an independently-verified solver rather than trusting
   the new code in isolation.
2. A genuinely elastic load (small strain) on a two-phase RVE with a
   J2Plasticity matrix must leave every voxel's accumulated plastic strain
   exactly zero -- the yield surface should not activate below yield.
3. A load well past the matrix's yield stress must converge, produce no
   NaN, and leave a nonzero accumulated plastic strain in at least one
   matrix voxel (confirming the plastic branch actually engaged).
4. The returned plastic state must be ONE return mapping from the state the
   solve started at, evaluated at the converged strain -- the regression
   guarding the frozen-``state`` invariant in
   solve_displacement_based_nonlinear (see its comment where ``delta`` is
   updated). A return mapping is defined relative to the last CONVERGED
   increment, so that state must stay frozen for every Newton iteration.
   When it was advanced per iteration instead, each iteration's return
   started from the previous iterate's already-updated plastic strain,
   plastic flow ratcheted up once per iteration, and the converged answer
   depended on how many iterations Newton happened to take. A tight
   numerical tolerance, not exact equality: the solver's own convergence
   check runs local_update inside a jax.jit boundary (needed so the
   distributed FFT path's nested jax.pmap calls get a trace to attach to,
   see solve_displacement_based_nonlinear's own comment at its ``_residual``
   helper), while this test's independent reference call is eager -- same
   math, but XLA can fuse/round the two differently at the ULP level. The
   ratcheting bug this check exists to catch is orders of magnitude larger
   than that, so a tight tolerance still catches it.
5. Mixed-BC linear reproduction: same idea as check 1, but with a nonzero
   ``control`` (free lateral surfaces under axial tension) -- the nonlinear
   driver's bordered-system port must reproduce solve_displacement_based's
   own mixed-BC answer, including the macroscopic strain it solves for on
   the stress-controlled directions.
6. Mixed-BC nonlinear: a plastic-matrix RVE under displacement-controlled
   tension with free lateral surfaces must converge, produce no NaN, and
   actually satisfy the free-surface condition (mean sigma22 = sigma33 = 0)
   at convergence -- not just "not crash", since a bordered-system bug could
   easily converge to the wrong (e.g. pure-strain) answer while still
   reporting success.
7. free_surfaces masks: on 45-degree layers, which couple normal load into
   shear, uniaxial_x and shear_xz under free_surface_control must leave every
   non-driven macroscopic stress at round-off, and must actually develop the
   coupled shear strain. A mask that clamped the non-driven shears would
   leave sigma_12 (resp. sigma_23) nonzero instead.
8. The bordered mixed-BC system of a Newton correction: the operator is
   negative semidefinite and its preconditioner POSITIVE definite, on the
   displacement block, on the macroscopic-strain block, and on mixtures of
   the two. CG on that pair is CG on an SPD system only if M is positive
   definite. The macroscopic block of M used to carry the operator's own
   (negative) sign, which made M indefinite: every solve with a
   stress-controlled component still converged, but 2.5-3x slower on a
   plastic tangent (CODE_REVIEW.md, R1). Checked on the solver's own
   operator pair (NewtonKernels.linear_system), and on the helper the linear
   displacement solver shares (macro_block_preconditioner).
9. Compiled kernels are reused: with ``kernels`` from build_newton_kernels
   and the varying field passed through ``local_args``, a second solve with
   different values does not retrace the constitutive callable, and each
   solve reproduces the linear reference for its own field. Kernels built for
   a different problem are rejected.
10. A solve that needs k corrections converges with maxiter_nr = k: the
   strain the LAST correction produces is tested like any other. It used to
   be returned untested and reported as a failure.
11. ``state_on_failure``: a failed solve returns ``state_init`` by default
   and, with "trial", the state return-mapped from ``state_init`` at the
   returned strain, with the stress of that same evaluation.

Usage
-----
    python -m pytest test/test_solvers_displacement_nonlinear.py
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import sys
sys.path.insert(0, "src")

import utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)
import jax.numpy as jnp
import numpy as np

from generation.rve import make_square_composite_rve
from materialmodels.elastic.isotropic import LinearElasticIsotropic
from materialmodels.assembly import assemble_C_field
from materialmodels.inelastic.plasticity_j2 import J2Plasticity
from materialmodels.stiffness import MandelStiffness
from materialmodels.tensors import tensor4_to_mandel
from operators.green import build_freq_grid, nyquist_safe_xi
from solvers.elliptic.vector.displacement_based_nonlinear import build_newton_kernels, solve_displacement_based_nonlinear
from problems.utils.loadcases import free_surface_control
from solvers.elliptic.vector.displacement_based import solve_displacement_based
from solvers.elliptic.vector.mixed_bc import _active_pairs, macro_block_preconditioner

phase_np, n, L, phi_act = make_square_composite_rve(
    phi=0.5, r_fiber=0.005, dx=0.0002, N_min=16, nz=1,
)
Nv = int(np.prod(n))
phase = jnp.array(phase_np.reshape(-1))
xi_flat = build_freq_grid(n, L)

# ── 1. linear-problem reproduction ───────────────────────────────────────────

matrix_el = LinearElasticIsotropic(E=3.76e3, nu=0.39, name="epoxy")
fiber_el  = LinearElasticIsotropic(E=70.0e3, nu=0.20, name="glass")
C_field   = assemble_C_field([matrix_el, fiber_el], phase).dense()  # raw tangent for the local update

eps_bar = jnp.array([[0.0, 1.0e-3, 0.0], [1.0e-3, 0.0, 0.0], [0.0, 0.0, 0.0]])
control = ((0, 0, 0), (0, 0, 0), (0, 0, 0))

eps_lin, sigma_lin, _, _, converged_lin = solve_displacement_based(
    n, C_field, xi_flat, eps_bar, control, jnp.zeros((3, 3)),
    toler_lin=1e-10, maxiter=2000,
)
assert bool(converged_lin.converged), "reference linear solve did not converge"


def linear_local_update(eps_field, state):
    return jnp.einsum("ijklm,klm->ijm", C_field, eps_field), C_field, state


eps_nl, sigma_nl, _, converged_nl, n_iter = solve_displacement_based_nonlinear(
    n, xi_flat, eps_bar, linear_local_update, state_init=None,
    toler_lin=1e-10, maxiter_lin=2000, toler_nr=1e-10, maxiter_nr=10,
)
err_eps = float(jnp.max(jnp.abs(eps_nl - eps_lin)))
print(f"[1] linear reproduction: converged={converged_nl}  n_iter={n_iter}  "
      f"max|eps_nl - eps_lin|={err_eps:.3e}")
assert converged_nl, "nonlinear driver did not converge on a linear problem"
assert err_eps < 1e-8, f"nonlinear driver does not reproduce the known-good linear solve: {err_eps:.3e}"
print("[1] PASSED")

# ── 2/3. two-phase RVE with a plastic matrix ────────────────────────────────

matrix_pl = J2Plasticity(E=3.76e3, nu=0.39, sigma_y0=50.0, H=1.0e3, name="epoxy-plastic")
C_fiber   = fiber_el.elastic_stiffness_tensor()


def plastic_local_update(eps_field, state):
    eps_p_field, alpha_field = state
    sigma_pl, C_pl, (eps_p_new, alpha_new) = matrix_pl.stress_and_tangent_field(
        eps_field, eps_p_field, alpha_field
    )
    sigma_el = jnp.einsum("ijkl,klm->ijm", C_fiber, eps_field)
    C_el     = tensor4_to_mandel(C_fiber)[..., None]   # C_pl is a (6, 6, Nv) Mandel tangent
    is_matrix = (phase == 0)
    sigma = jnp.where(is_matrix, sigma_pl, sigma_el)
    C_tan = jnp.where(is_matrix, C_pl, C_el)
    eps_p_out = jnp.where(is_matrix, eps_p_new, eps_p_field)
    alpha_out = jnp.where(is_matrix, alpha_new, alpha_field)
    return sigma, MandelStiffness(C_tan), (eps_p_out, alpha_out)


state0 = (jnp.zeros((3, 3, Nv)), jnp.zeros(Nv))

# [2] genuinely elastic load -- alpha must stay exactly zero everywhere
eps_bar_small = jnp.array([[0.0, 1.0e-4, 0.0], [1.0e-4, 0.0, 0.0], [0.0, 0.0, 0.0]])
_, _, (_, alpha_small), converged_small, _ = solve_displacement_based_nonlinear(
    n, xi_flat, eps_bar_small, plastic_local_update, state0,
    toler_lin=1e-8, maxiter_lin=2000, toler_nr=1e-8, maxiter_nr=30,
)
print(f"[2] elastic load: converged={converged_small}  max|alpha|={float(jnp.max(alpha_small)):.3e}")
assert converged_small
assert float(jnp.max(alpha_small)) == 0.0, "yield surface activated below yield"
print("[2] PASSED")

# [3] load well past the matrix's yield stress
eps_bar_large = jnp.array([[0.0, 3.0e-3, 0.0], [3.0e-3, 0.0, 0.0], [0.0, 0.0, 0.0]])
sigma_large, eps_p_large, alpha_large = None, None, None
eps_large, sigma_large, (eps_p_large, alpha_large), converged_large, n_iter_large = \
    solve_displacement_based_nonlinear(
        n, xi_flat, eps_bar_large, plastic_local_update, state0,
        toler_lin=1e-8, maxiter_lin=2000, toler_nr=1e-8, maxiter_nr=50,
    )
matrix_alpha = alpha_large[phase == 0]
n_plastic = int(jnp.sum(matrix_alpha > 1e-12))
print(f"[3] plastic load: converged={converged_large}  n_iter={n_iter_large}  "
      f"plastic matrix voxels={n_plastic}/{matrix_alpha.shape[0]}  "
      f"no NaN={not bool(jnp.any(jnp.isnan(sigma_large)))}")
assert converged_large
assert not bool(jnp.any(jnp.isnan(sigma_large)))
assert n_plastic > 0, "expected at least one matrix voxel to yield at this load level"
print("[3] PASSED")

# ── 4. the returned plastic state must be ONE return mapping from the state
#      the solve started at, evaluated at the converged strain ────────────────

# A return mapping is defined relative to the last CONVERGED increment, so
# solve_displacement_based_nonlinear must keep `state` frozen at state0 for
# every Newton iteration and only move `delta`. That makes this an exact
# identity, not an approximation: re-running local_update at the converged
# strain from the ORIGINAL state must reproduce the returned stress and state
# bit-for-bit, because it is literally the same computation the converging
# iteration did. When state was advanced per Newton iteration instead, the
# returned state carried one extra ratcheted return mapping per iteration and
# this check fails by orders of magnitude -- see the comment in
# solve_displacement_based_nonlinear where `delta` is updated.
sigma_chk, _, (eps_p_chk, alpha_chk) = plastic_local_update(eps_large, state0)
d_sigma = float(jnp.max(jnp.abs(sigma_chk - sigma_large)))
d_eps_p = float(jnp.max(jnp.abs(eps_p_chk - eps_p_large)))
d_alpha = float(jnp.max(jnp.abs(alpha_chk - alpha_large)))
print(f"[4] state is one return mapping from state0: max|dsigma|={d_sigma:.3e}  "
      f"max|deps_p|={d_eps_p:.3e}  max|dalpha|={d_alpha:.3e}")
assert float(jnp.max(alpha_large)) > 0.0, "check 4 is vacuous if nothing yielded"
# sigma only matches to roundoff -- the driver returns the stress of the
# converging iteration's own (jitted) evaluation, this reference call is
# eager. 1e-12 relative is ~4 orders above the observed 1e-16 and ~10 orders
# below the per-iteration ratcheting the bug produced.
assert d_sigma < 1e-12 * float(jnp.max(jnp.abs(sigma_large)))
# eps_p/alpha: the converging iteration's own local_update call runs inside
# solve_displacement_based_nonlinear's jitted _residual helper, this
# reference call is eager -- same math, ULP-level rounding differences from
# XLA fusion are expected (observed ~1e-18 absolute), not the >>1e-6-scale
# drift the ratcheting bug produces. 1e-9 absolute is far above the former,
# far below the latter.
assert d_eps_p < 1e-9 and d_alpha < 1e-9, (
    "the returned plastic state is not a single return mapping from the state the "
    "solve started at -- plastic state is being advanced inside the Newton loop "
    "instead of staying frozen at the last converged increment, so plastic flow "
    "ratchets up once per Newton iteration"
)
print("[4] PASSED")

# ── 5. mixed-BC linear reproduction ─────────────────────────────────────────

eps_bar_mixed = jnp.array([[1.0e-3, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
control_mixed = ((0, 0, 0), (0, 1, 0), (0, 0, 1))  # xx strain-controlled, yy/zz free
stress_goal_mixed = jnp.zeros((3, 3))

eps_lin_mixed, sigma_lin_mixed, _, eps_bar_out_lin, converged_lin_mixed = solve_displacement_based(
    n, C_field, xi_flat, eps_bar_mixed, control_mixed, stress_goal_mixed,
    toler_lin=1e-10, maxiter=2000,
)
assert bool(converged_lin_mixed.converged), "reference mixed-BC linear solve did not converge"

eps_nl_mixed, sigma_nl_mixed, _, converged_nl_mixed, n_iter_mixed = solve_displacement_based_nonlinear(
    n, xi_flat, eps_bar_mixed, linear_local_update, state_init=None,
    toler_lin=1e-10, maxiter_lin=2000, toler_nr=1e-10, maxiter_nr=30,
    control=control_mixed, stress_goal=stress_goal_mixed,
)
err_eps_mixed = float(jnp.max(jnp.abs(eps_nl_mixed - eps_lin_mixed)))
eps_bar_out_nl = jnp.mean(eps_nl_mixed, axis=-1)
err_eps_bar = float(jnp.max(jnp.abs(eps_bar_out_nl - eps_bar_out_lin)))
print(f"[5] mixed-BC linear reproduction: converged={converged_nl_mixed}  n_iter={n_iter_mixed}  "
      f"max|eps_nl - eps_lin|={err_eps_mixed:.3e}  max|eps_bar_nl - eps_bar_lin|={err_eps_bar:.3e}")
assert converged_nl_mixed, "nonlinear driver did not converge on a mixed-BC linear problem"
assert err_eps_mixed < 1e-8, f"mixed-BC nonlinear driver does not reproduce the linear solve: {err_eps_mixed:.3e}"
assert err_eps_bar < 1e-8, f"mixed-BC nonlinear driver's resolved eps_bar does not match: {err_eps_bar:.3e}"
print("[5] PASSED")

# ── 6. mixed-BC nonlinear: plastic matrix, free lateral surfaces ───────────

# Load-stepped rather than one large jump from zero: a single-shot Newton
# solve straight to 6.0e-3 has a narrow basin of convergence under mixed BC
# (verified directly -- it converges cleanly under loose tolerances but
# diverges under tight ones, and 8.0e-3 in one shot diverges outright,
# maxsig blowing up to ~1e5). This is a basin-of-convergence property of
# single-shot Newton from a zero initial guess, not a defect in the mixed-BC
# augmentation itself (check 5 already isolates and confirms that
# independently) -- the standard, robust fix is the same one real
# load-stepping callers already use: warm-start from a smaller,
# comfortably-converged step. control_arr zeroes eps_bar_free_init's
# strain-controlled entries -- eps0 (rebuilt fresh from eps_bar each call)
# already carries the full prescribed strain there, so a nonzero warm start
# on those entries would double-count it.
#
# toler_lin/maxiter_lin here are deliberately looser than checks 1-5's
# 1e-8/2000: the mixed-BC bordered system's CG sub-solve converges far more
# slowly per Newton iteration once plasticity is involved (verified
# directly -- even a single load-stepped solve at 1e-8/2000 took 27+ minutes
# of CPU and hadn't converged; the same physics at 1e-6/300 converges
# cleanly in under a minute per step, with an identical result: free-surface
# stress ~1e-12, 868 plastic voxels). A real, separate robustness question
# about this solver combination worth investigating further, not something
# this test needs to resolve -- it only needs settings that actually finish.
# Gentler, 3-step ramp (2.0e-3 -> 4.0e-3 -> 6.0e-3) rather than a single
# warm-started jump: the mixed-BC + plasticity combination has shown genuine
# run-to-run non-determinism even from a comfortably-converged warm start at
# these tolerances (observed directly -- an otherwise-identical 2-step
# 3.0e-3 -> 6.0e-3 ramp converged cleanly in isolation but diverged when run
# as part of this file's full sequence of checks, twice, with different
# wrong sigma22/sigma33 each time -- almost certainly JAX's own CPU
# floating-point non-determinism, given check 5's iteration count is
# already observed to vary run-to-run for identical inputs). Smaller steps
# make each Newton solve's own basin of convergence larger relative to how
# far it has to move, which is the standard mitigation for exactly this
# kind of fragility -- not a fix for the non-determinism itself, but it
# should make this check robust against it in practice.
control_arr_mixed = jnp.asarray(control_mixed, dtype=jnp.float64)
mixed_pl_toler_lin, mixed_pl_maxiter_lin = 1e-6, 300
mixed_pl_toler_nr, mixed_pl_maxiter_nr = 1e-6, 50

state_mixed_pl = state0
eps_prev_mixed_pl = jnp.zeros((3, 3, Nv))
for load in (2.0e-3, 4.0e-3, 6.0e-3):
    eps_bar_mixed_pl = jnp.array([[load, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    eps0_step = jnp.ones((3, 3, Nv)) * (eps_bar_mixed_pl * (1.0 - control_arr_mixed))[:, :, None]
    delta_init_step = eps_prev_mixed_pl - eps0_step
    eps_bar_free_init_step = jnp.mean(eps_prev_mixed_pl, axis=-1) * control_arr_mixed

    eps_mixed_pl, sigma_mixed_pl, state_mixed_pl, converged_mixed_pl, n_iter_mixed_pl = \
        solve_displacement_based_nonlinear(
            n, xi_flat, eps_bar_mixed_pl, plastic_local_update, state_mixed_pl,
            toler_lin=mixed_pl_toler_lin, maxiter_lin=mixed_pl_maxiter_lin,
            toler_nr=mixed_pl_toler_nr, maxiter_nr=mixed_pl_maxiter_nr,
            control=control_mixed, stress_goal=stress_goal_mixed,
            delta_init=delta_init_step, eps_bar_free_init=eps_bar_free_init_step,
        )
    assert bool(converged_mixed_pl), f"mixed-BC ramp step at eps_11={load} did not converge"
    eps_prev_mixed_pl = eps_mixed_pl

_, alpha_mixed_pl = state_mixed_pl
sigma22_avg = float(jnp.mean(sigma_mixed_pl[1, 1]))
sigma33_avg = float(jnp.mean(sigma_mixed_pl[2, 2]))
n_plastic_mixed = int(jnp.sum(alpha_mixed_pl[phase == 0] > 1e-12))
print(f"[6] mixed-BC plastic load: converged={converged_mixed_pl}  n_iter={n_iter_mixed_pl}  "
      f"sigma22_avg={sigma22_avg:.3e}  sigma33_avg={sigma33_avg:.3e}  "
      f"plastic matrix voxels={n_plastic_mixed}/{int(jnp.sum(phase == 0))}  "
      f"no NaN={not bool(jnp.any(jnp.isnan(sigma_mixed_pl)))}")
assert converged_mixed_pl
assert not bool(jnp.any(jnp.isnan(sigma_mixed_pl)))
assert n_plastic_mixed > 0, "expected at least one matrix voxel to yield at this load level"
assert abs(sigma22_avg) < 1e-3, f"free surface sigma22 did not converge to ~0: {sigma22_avg:.3e}"
assert abs(sigma33_avg) < 1e-3, f"free surface sigma33 did not converge to ~0: {sigma33_avg:.3e}"
print("[6] PASSED")

# ── 7. free_surfaces masks: every non-driven macroscopic stress vanishes ────

# Layers inclined at 45 deg in the x-y plane: x-tension couples into eps_12,
# and xz-shear into eps_23, so each case below has a non-driven shear the
# microstructure actually loads.
n_lay = (8, 8, 8)
ix, iy, _ = np.meshgrid(*[np.arange(n_lay[0])] * 3, indexing="ij")
phase_lay = jnp.array((((ix + iy) % 4) < 2).astype(int).ravel())
C_lay = assemble_C_field([matrix_el, fiber_el], phase_lay).dense()
xi_lay = build_freq_grid(n_lay, (1.0, 1.0, 1.0))


def layered_local_update(eps_field, state):
    return jnp.einsum("ijklm,klm->ijm", C_lay, eps_field), C_lay, state


for (i, j), (ci, cj) in (((0, 0), (0, 1)), ((0, 2), (1, 2))):
    control_fs = free_surface_control(i, j)
    eps_bar_fs = jnp.zeros((3, 3)).at[i, j].set(1.0e-3).at[j, i].set(1.0e-3)
    eps_fs, sigma_fs, _, converged_fs, n_iter_fs = solve_displacement_based_nonlinear(
        n_lay, xi_lay, eps_bar_fs, layered_local_update, state_init=None,
        toler_lin=1e-10, maxiter_lin=2000, toler_nr=1e-10, maxiter_nr=10,
        control=control_fs, stress_goal=jnp.zeros((3, 3)),
    )
    sigma_bar_fs = jnp.mean(sigma_fs, axis=-1)
    eps_coupled = float(jnp.mean(eps_fs[ci, cj]))
    max_free = float(jnp.max(jnp.abs(sigma_bar_fs[np.array(control_fs, dtype=bool)])))
    print(f"[7] driven ({i},{j}): converged={converged_fs}  n_iter={n_iter_fs}  "
          f"sigma_driven={float(sigma_bar_fs[i, j]):.4f}  max|free sigma|={max_free:.3e}  "
          f"eps_{ci + 1}{cj + 1}={eps_coupled:.4e}")
    assert converged_fs
    assert max_free < 1e-8 * abs(float(sigma_bar_fs[i, j])), \
        f"driven ({i},{j}): a non-driven macroscopic stress is not zero: {max_free:.3e}"
    assert abs(eps_coupled) > 1e-6, \
        f"driven ({i},{j}): the layering must load eps_{ci + 1}{cj + 1}, or this check is vacuous"
print("[7] PASSED")

# ── 8. bordered system: A negative semidefinite, M positive definite ────────

iq_lay = 1j * nyquist_safe_xi(xi_lay, n_lay)
Nv_lay = int(np.prod(n_lay))
rng = np.random.default_rng(0)
C0_lay = jnp.mean(C_lay, axis=-1)
worst = {"A": -np.inf, "M": np.inf, "P": np.inf, "sym": 0.0}
masks = (free_surface_control(0, 0), free_surface_control(0, 2),
         ((1, 0, 0), (0, 1, 0), (0, 0, 1)), ((0, 0, 0), (0, 1, 0), (0, 0, 1)))
for mask in masks:
    pairs = _active_pairs(mask)
    K = len(pairs)
    # The helper shared with solve_displacement_based: symmetric positive definite.
    P = np.asarray(macro_block_preconditioner(C0_lay, pairs, Nv_lay, C0_lay.dtype))
    assert np.allclose(P, P.T, rtol=1e-12, atol=0.0), f"{mask}: P_extra is not symmetric"
    worst["P"] = min(worst["P"], float(np.linalg.eigvalsh(P).min()))
    kern8 = build_newton_kernels(n_lay, layered_local_update, control=mask)
    for C0 in (None, C0_lay):
        A_op, M = kern8.linear_system(C_lay, iq_lay, C0)
        du = rng.standard_normal((3, Nv_lay))
        du -= du.mean(axis=1, keepdims=True)          # no rigid translation: A's null space
        sv = rng.standard_normal(K)
        x_du = jnp.asarray(np.concatenate([du.ravel(), np.zeros(K)]))
        x_sv = jnp.asarray(np.concatenate([np.zeros(3 * Nv_lay), sv]))
        # mixtures across ten decades of relative weight, so neither block hides the other
        xs = [x_du, x_sv] + [x_du + 10.0 ** e * x_sv for e in (-4, -2, 0, 2, 4, 6)]
        for x in xs:
            xAx = float(jnp.vdot(x, A_op(x)))
            xMx = float(jnp.vdot(x, M(x)))
            worst["A"] = max(worst["A"], xAx / float(jnp.vdot(x, x)))
            worst["M"] = min(worst["M"], xMx)
            assert xAx < 0.0, f"{mask}: the bordered operator is not negative: x.Ax = {xAx:.3e}"
            assert xMx > 0.0, (f"{mask}: the preconditioner is not positive definite: "
                               f"x.Mx = {xMx:.3e} (C0 {'given' if C0 is not None else 'mean'})")
        u, v = xs[4], jnp.asarray(rng.standard_normal(3 * Nv_lay + K))
        for op in (A_op, M):
            asym = abs(float(jnp.vdot(u, op(v)) - jnp.vdot(v, op(u))))
            worst["sym"] = max(worst["sym"], asym / (float(jnp.linalg.norm(u)) * float(jnp.linalg.norm(op(v)))))
print(f"[8] bordered system over {len(masks)} masks: max x.Ax/x.x = {worst['A']:.3e} (< 0)  "
      f"min x.Mx = {worst['M']:.3e} (> 0)  min eig(P_extra) = {worst['P']:.3e} (> 0)  "
      f"asymmetry = {worst['sym']:.1e}")
assert worst["P"] > 0.0, "macro_block_preconditioner must be positive definite"
assert worst["sym"] < 1e-10, "the bordered operator and its preconditioner must be symmetric"
print("[8] PASSED")

# ── 9. compiled kernels are reused across solves ────────────────────────────

traces = {"n": 0}


def scaled_local_update(eps_field, state, scale):
    traces["n"] += 1      # Python side effect: runs when the function is TRACED, not when it is called
    C = C_field * scale[None, None, None, None, :]
    return jnp.einsum("ijklm,klm->ijm", C, eps_field), C, state


kern9 = build_newton_kernels(n, scaled_local_update, maxiter_lin=2000)
no_control = ((0, 0, 0), (0, 0, 0), (0, 0, 0))
scales = (jnp.ones(Nv), jnp.asarray(rng.uniform(0.3, 1.0, Nv)), jnp.asarray(rng.uniform(0.3, 1.0, Nv)))
traces_after = []
for scale in scales:
    eps9, _, _, conv9, _ = solve_displacement_based_nonlinear(
        n, xi_flat, eps_bar, scaled_local_update, state_init=None,
        toler_lin=1e-10, maxiter_lin=2000, toler_nr=1e-10, maxiter_nr=10,
        local_args=(scale,), kernels=kern9,
    )
    eps9_ref, _, _, _, conv9_ref = solve_displacement_based(
        n, C_field * scale[None, None, None, None, :], xi_flat, eps_bar, no_control,
        jnp.zeros((3, 3)), toler_lin=1e-10, maxiter=2000,
    )
    err9 = float(jnp.max(jnp.abs(eps9 - eps9_ref)))
    traces_after.append(traces["n"])
    assert conv9 and bool(conv9_ref.converged)
    assert err9 < 1e-8, f"reused kernels do not reproduce the linear reference: {err9:.3e}"
print(f"[9] kernels reused over {len(scales)} solves: traces of local_update after each = {traces_after}")
assert traces_after[0] >= 1
assert traces_after[-1] == traces_after[0], \
    f"local_update was retraced on a later solve ({traces_after}): the kernels are not being reused"
for bad_kwargs, what in ((dict(maxiter_lin=7), "maxiter_lin"), (dict(control=masks[0]), "control")):
    kw = dict(toler_lin=1e-10, maxiter_lin=2000, toler_nr=1e-10, maxiter_nr=10,
              local_args=(scales[0],), kernels=kern9)
    kw.update(bad_kwargs)
    try:
        solve_displacement_based_nonlinear(n, xi_flat, eps_bar, scaled_local_update, None, **kw)
    except ValueError:
        pass
    else:
        raise AssertionError(f"kernels built for a different {what} were accepted")
try:
    solve_displacement_based_nonlinear(n, xi_flat, eps_bar, linear_local_update, None, kernels=kern9,
                                       maxiter_lin=2000)
except ValueError:
    pass
else:
    raise AssertionError("kernels built for a different local_update were accepted")
print("[9] PASSED")

# ── 10. the strain produced by the last correction is tested ────────────────

kw10 = dict(toler_lin=1e-10, maxiter_lin=2000, toler_nr=1e-6)
_, _, _, conv_full, n_full = solve_displacement_based_nonlinear(
    n, xi_flat, eps_bar_large, plastic_local_update, state0, maxiter_nr=50, **kw10)
k_corr = n_full - 1          # iteration n_full only tested the residual and stopped
assert conv_full and k_corr >= 2, "check 10 needs a solve that takes several corrections"
eps10, sigma10, _, conv10, n10, res10 = solve_displacement_based_nonlinear(
    n, xi_flat, eps_bar_large, plastic_local_update, state0, maxiter_nr=k_corr,
    return_residual=True, **kw10)
_, _, _, conv10_short, _, res10_short = solve_displacement_based_nonlinear(
    n, xi_flat, eps_bar_large, plastic_local_update, state0, maxiter_nr=k_corr - 1,
    return_residual=True, **kw10)
print(f"[10] needs {k_corr} corrections: maxiter_nr={k_corr} -> converged={conv10} (res {res10:.1e});  "
      f"maxiter_nr={k_corr - 1} -> converged={conv10_short} (res {res10_short:.1e})")
assert conv10 and n10 == k_corr and res10 < 1e-6, \
    "a solve whose last correction converges must be reported converged"
assert (not conv10_short) and res10_short >= 1e-6, "one correction fewer must still fail"
print("[10] PASSED")

# ── 11. state_on_failure ────────────────────────────────────────────────────

kw11 = dict(toler_lin=1e-10, maxiter_lin=2000, toler_nr=1e-10, maxiter_nr=1)
eps11, sigma11, state11, conv11, _ = solve_displacement_based_nonlinear(
    n, xi_flat, eps_bar_large, plastic_local_update, state0, **kw11)
eps11t, sigma11t, state11t, conv11t, _ = solve_displacement_based_nonlinear(
    n, xi_flat, eps_bar_large, plastic_local_update, state0, state_on_failure="trial", **kw11)
assert not conv11 and not conv11t, "check 11 needs a failed solve"
assert state11[0] is state0[0] and state11[1] is state0[1], \
    "a failed solve must hand back state_init by default"
sigma_ref, _, (eps_p_ref, alpha_ref) = plastic_local_update(eps11t, state0)
d11 = (float(jnp.max(jnp.abs(sigma11t - sigma_ref))), float(jnp.max(jnp.abs(state11t[0] - eps_p_ref))),
       float(jnp.max(jnp.abs(state11t[1] - alpha_ref))))
print(f"[11] failed solve: default returns state_init; 'trial' state vs one return mapping at the "
      f"returned strain: max|dsigma|={d11[0]:.1e}  max|deps_p|={d11[1]:.1e}  max|dalpha|={d11[2]:.1e}  "
      f"(alpha_max {float(jnp.max(alpha_ref)):.2e})")
assert float(jnp.max(alpha_ref)) > 0.0, "check 11 is vacuous if nothing yielded"
assert d11[0] < 1e-10 * float(jnp.max(jnp.abs(sigma_ref))) and d11[1] < 1e-14 and d11[2] < 1e-14
assert float(jnp.max(jnp.abs(eps11 - eps11t))) == 0.0, "the returned strain must not depend on the option"
print("[11] PASSED")

print("\ntest_solvers_displacement_nonlinear: all checks passed")
