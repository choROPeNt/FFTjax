"""
solvers/elliptic/vector/displacement_based_nonlinear.py: the Newton-outer /
CG-inner solve for a nonlinear per-voxel constitutive law.

1. A linear local_update reproduces solve_displacement_based.
2. Elastic load on a J2-matrix RVE: alpha stays exactly zero.
3. Load past yield: converges, no NaN, some matrix voxels yield.
4. The returned plastic state is ONE return mapping from state_init at the
   converged strain: state must stay frozen at the last converged increment
   for every Newton iteration (advancing it per iteration ratcheted plastic
   flow once per iteration). Tolerance, not equality: the solver evaluates
   local_update under jit, the reference eagerly.
5. Mixed BC (free lateral surfaces), linear: reproduces solve_displacement_based,
   including the solved macroscopic strain.
6. Mixed BC, plastic matrix: converges and actually satisfies sigma22 = sigma33 = 0.
7. free_surface_control on 45-degree layers: every non-driven macroscopic
   stress vanishes and the coupled shear strain develops.
8. Bordered mixed-BC system of a Newton correction: operator negative
   semidefinite, preconditioner positive definite (an indefinite macro block
   once made plastic solves 2.5-3x slower), both symmetric; also for
   macro_block_preconditioner, shared with the linear solver.
9. Kernels from build_newton_kernels are reused (no retrace for new
   local_args) and kernels built for a different problem are rejected.
10. A solve needing k corrections converges with maxiter_nr = k (the last
    correction's strain is tested, not returned untested as a failure).
11. state_on_failure: default returns state_init; "trial" returns the state
    return-mapped from state_init at the returned strain.
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import sys
sys.path.insert(0, "src")

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

from typing import Any
import jax.numpy as jnp
import numpy as np
import pytest

from fftjax.generation.rve import make_square_composite_rve
from fftjax.materialmodels.elastic.isotropic import LinearElasticIsotropic
from fftjax.materialmodels.assembly import assemble_C_field
from fftjax.materialmodels.inelastic.plasticity_j2 import J2Plasticity
from fftjax.materialmodels.stiffness import MandelStiffness
from fftjax.materialmodels.tensors import tensor4_to_mandel
from fftjax.operators.green import build_freq_grid, nyquist_safe_xi
from fftjax.solvers.elliptic.vector.displacement_based_nonlinear import build_newton_kernels, solve_displacement_based_nonlinear
from fftjax.problems.utils.loadcases import free_surface_control
from fftjax.solvers.elliptic.vector.displacement_based import solve_displacement_based
from fftjax.solvers.elliptic.vector.mixed_bc import _active_pairs, macro_block_preconditioner

phase_np, n, L, _ = make_square_composite_rve(phi=0.5, r_fiber=0.005, dx=0.0002, N_min=16, nz=1)
Nv = int(np.prod(n))
phase = jnp.array(phase_np.reshape(-1))
xi_flat = build_freq_grid(n, L)

matrix_el = LinearElasticIsotropic(E=3.76e3, nu=0.39, name="epoxy")
fiber_el = LinearElasticIsotropic(E=70.0e3, nu=0.20, name="glass")
C_field = assemble_C_field([matrix_el, fiber_el], phase).dense()  # raw tangent for the local update
NO_CONTROL = ((0, 0, 0), (0, 0, 0), (0, 0, 0))
eps_bar = jnp.array([[0.0, 1.0e-3, 0.0], [1.0e-3, 0.0, 0.0], [0.0, 0.0, 0.0]])
eps_bar_large = jnp.array([[0.0, 3.0e-3, 0.0], [3.0e-3, 0.0, 0.0], [0.0, 0.0, 0.0]])
control_mixed = ((0, 0, 0), (0, 1, 0), (0, 0, 1))  # xx strain-controlled, yy/zz free

matrix_pl = J2Plasticity(E=3.76e3, nu=0.39, sigma_y0=50.0, H=1.0e3, name="epoxy-plastic")
C_fiber = fiber_el.elastic_stiffness_tensor()
state0 = (jnp.zeros((3, 3, Nv)), jnp.zeros(Nv))


def linear_local_update(eps_field, state):
    return jnp.einsum("ijklm,klm->ijm", C_field, eps_field), C_field, state


def plastic_local_update(eps_field, state) -> tuple[jnp.ndarray, Any, Any]:
    eps_p_field, alpha_field = state
    sigma_pl, C_pl, (eps_p_new, alpha_new) = matrix_pl.stress_and_tangent_field(eps_field, (eps_p_field, alpha_field))
    sigma_el = jnp.einsum("ijkl,klm->ijm", C_fiber, eps_field)
    C_el = tensor4_to_mandel(C_fiber)[..., None]   # C_pl is a (6, 6, Nv) Mandel tangent
    is_matrix = (phase == 0)
    return (jnp.where(is_matrix, sigma_pl, sigma_el), MandelStiffness(jnp.where(is_matrix, C_pl, C_el)),
            (jnp.where(is_matrix, eps_p_new, eps_p_field), jnp.where(is_matrix, alpha_new, alpha_field)))


# 45-degree layers in the x-y plane: x-tension couples into eps_12, xz-shear into eps_23
n_lay = (8, 8, 8)
Nv_lay = int(np.prod(n_lay))
_ix, _iy, _ = np.meshgrid(*[np.arange(n_lay[0])] * 3, indexing="ij")
C_lay = assemble_C_field([matrix_el, fiber_el], jnp.array((((_ix + _iy) % 4) < 2).astype(int).ravel())).dense()
xi_lay = build_freq_grid(n_lay, (1.0, 1.0, 1.0))


def layered_local_update(eps_field, state):
    return jnp.einsum("ijklm,klm->ijm", C_lay, eps_field), C_lay, state


MASKS = (free_surface_control(0, 0), free_surface_control(0, 2),
         ((1, 0, 0), (0, 1, 0), (0, 0, 1)), ((0, 0, 0), (0, 1, 0), (0, 0, 1)))


@pytest.fixture(scope="module")
def plastic_solve():
    """Load well past the matrix's yield stress."""
    return solve_displacement_based_nonlinear(
        n, xi_flat, eps_bar_large, plastic_local_update, state0,
        toler_lin=1e-8, maxiter_lin=2000, toler_nr=1e-8, maxiter_nr=50)


def test_linear_reproduction():
    eps_lin, _, _, _, status = solve_displacement_based(
        n, C_field, xi_flat, eps_bar, NO_CONTROL, jnp.zeros((3, 3)), toler_lin=1e-10, maxiter_lin=2000)
    assert bool(status.converged)
    eps_nl, _, _, converged, _ = solve_displacement_based_nonlinear(
        n, xi_flat, eps_bar, linear_local_update, state_init=None,
        toler_lin=1e-10, maxiter_lin=2000, toler_nr=1e-10, maxiter_nr=10)
    assert converged
    assert float(jnp.max(jnp.abs(eps_nl - eps_lin))) < 1e-8


def test_elastic_load_does_not_yield():
    eps_small = jnp.array([[0.0, 1.0e-4, 0.0], [1.0e-4, 0.0, 0.0], [0.0, 0.0, 0.0]])
    _, _, (_, alpha), converged, _ = solve_displacement_based_nonlinear(
        n, xi_flat, eps_small, plastic_local_update, state0,
        toler_lin=1e-8, maxiter_lin=2000, toler_nr=1e-8, maxiter_nr=30)
    assert converged
    assert float(jnp.max(alpha)) == 0.0, "yield surface activated below yield"


def test_plastic_load(plastic_solve):
    _, sigma, (_, alpha), converged, _ = plastic_solve
    assert converged
    assert not bool(jnp.any(jnp.isnan(sigma)))
    assert int(jnp.sum(alpha[phase == 0] > 1e-12)) > 0, "no matrix voxel yielded"


def test_returned_state_is_one_return_mapping(plastic_solve):
    eps, sigma, (eps_p, alpha), _, _ = plastic_solve
    assert float(jnp.max(alpha)) > 0.0, "vacuous if nothing yielded"
    sigma_chk, _, (eps_p_chk, alpha_chk) = plastic_local_update(eps, state0)
    # ~4 orders above the observed round-off, ~10 below the ratcheting bug
    assert float(jnp.max(jnp.abs(sigma_chk - sigma))) < 1e-12 * float(jnp.max(jnp.abs(sigma)))
    assert float(jnp.max(jnp.abs(eps_p_chk - eps_p))) < 1e-9
    assert float(jnp.max(jnp.abs(alpha_chk - alpha))) < 1e-9


def test_mixed_bc_linear_reproduction():
    eps_bar_mixed = jnp.zeros((3, 3)).at[0, 0].set(1.0e-3)
    eps_lin, _, _, eps_bar_lin, status = solve_displacement_based(
        n, C_field, xi_flat, eps_bar_mixed, control_mixed, jnp.zeros((3, 3)), toler_lin=1e-10, maxiter_lin=2000)
    assert bool(status.converged)
    eps_nl, _, _, converged, _ = solve_displacement_based_nonlinear(
        n, xi_flat, eps_bar_mixed, linear_local_update, state_init=None,
        toler_lin=1e-10, maxiter_lin=2000, toler_nr=1e-10, maxiter_nr=30,
        control=control_mixed, stress_goal=jnp.zeros((3, 3)))
    assert converged
    assert float(jnp.max(jnp.abs(eps_nl - eps_lin))) < 1e-8
    assert float(jnp.max(jnp.abs(jnp.mean(eps_nl, axis=-1) - eps_bar_lin))) < 1e-8


def test_mixed_bc_plastic_free_surfaces():
    # Load-stepped 2e-3 -> 4e-3 -> 6e-3, each step warm-started from the last:
    # single-shot Newton from zero has a narrow basin under mixed BC + plasticity
    # (6e-3 at once diverges under tight tolerances). The warm start zeroes the
    # strain-controlled entries, which eps0 already carries. Looser CG
    # tolerance: at 1e-8/2000 one step took 27+ minutes, 1e-6/300 gives the same answer.
    control_arr = jnp.asarray(control_mixed, dtype=jnp.float64)
    state = state0
    eps_prev = jnp.zeros((3, 3, Nv))
    for load in (2.0e-3, 4.0e-3, 6.0e-3):
        eps_bar_step = jnp.zeros((3, 3)).at[0, 0].set(load)
        eps0_step = jnp.ones((3, 3, Nv)) * (eps_bar_step * (1.0 - control_arr))[:, :, None]
        eps, sigma, state, converged, _ = solve_displacement_based_nonlinear(
            n, xi_flat, eps_bar_step, plastic_local_update, state,
            toler_lin=1e-6, maxiter_lin=300, toler_nr=1e-6, maxiter_nr=50,
            control=control_mixed, stress_goal=jnp.zeros((3, 3)),
            delta_init=eps_prev - eps0_step, eps_bar_free_init=jnp.mean(eps_prev, axis=-1) * control_arr)
        assert bool(converged), f"ramp step eps_11={load} did not converge"
        eps_prev = eps

    _, alpha = state
    assert not bool(jnp.any(jnp.isnan(sigma)))
    assert int(jnp.sum(alpha[phase == 0] > 1e-12)) > 0
    assert abs(float(jnp.mean(sigma[1, 1]))) < 1e-3
    assert abs(float(jnp.mean(sigma[2, 2]))) < 1e-3


@pytest.mark.parametrize("driven, coupled", [((0, 0), (0, 1)), ((0, 2), (1, 2))])
def test_free_surface_masks(driven, coupled):
    (i, j), (ci, cj) = driven, coupled
    control = free_surface_control(i, j)
    eps_fs, sigma_fs, _, converged, _ = solve_displacement_based_nonlinear(
        n_lay, xi_lay, jnp.zeros((3, 3)).at[i, j].set(1.0e-3).at[j, i].set(1.0e-3), layered_local_update,
        state_init=None, toler_lin=1e-10, maxiter_lin=2000, toler_nr=1e-10, maxiter_nr=10,
        control=control, stress_goal=jnp.zeros((3, 3)))
    assert converged
    sigma_bar = jnp.mean(sigma_fs, axis=-1)
    max_free = float(jnp.max(jnp.abs(sigma_bar[np.array(control, dtype=bool)])))
    assert max_free < 1e-8 * abs(float(sigma_bar[i, j])), "a non-driven macroscopic stress is not zero"
    assert abs(float(jnp.mean(eps_fs[ci, cj]))) > 1e-6, "the layering must load the coupled shear"


@pytest.mark.parametrize("mask", MASKS)
def test_bordered_system_definiteness(mask):
    rng = np.random.default_rng(0)
    iq_lay = 1j * nyquist_safe_xi(xi_lay, n_lay)
    C0_lay = jnp.mean(C_lay, axis=-1)
    pairs = _active_pairs(mask)
    K = len(pairs)
    P = np.asarray(macro_block_preconditioner(C0_lay, pairs, Nv_lay, C0_lay.dtype))
    assert np.allclose(P, P.T, rtol=1e-12, atol=0.0)
    assert float(np.linalg.eigvalsh(P).min()) > 0.0, "macro_block_preconditioner must be positive definite"

    kern = build_newton_kernels(n_lay, layered_local_update, control=mask)
    for C0 in (None, C0_lay):
        A_op, M = kern.linear_system(C_lay, iq_lay, C0)
        du = rng.standard_normal((3, Nv_lay))
        du -= du.mean(axis=1, keepdims=True)          # no rigid translation: A's null space
        x_du = jnp.asarray(np.concatenate([du.ravel(), np.zeros(K)]))
        x_sv = jnp.asarray(np.concatenate([np.zeros(3 * Nv_lay), rng.standard_normal(K)]))
        # mixtures across ten decades of relative weight, so neither block hides the other
        xs = [x_du, x_sv] + [x_du + 10.0 ** e * x_sv for e in (-4, -2, 0, 2, 4, 6)]
        for x in xs:
            assert float(jnp.vdot(x, A_op(x))) < 0.0, "the bordered operator is not negative"
            assert float(jnp.vdot(x, M(x))) > 0.0, "the preconditioner is not positive definite"
        u, v = xs[4], jnp.asarray(rng.standard_normal(3 * Nv_lay + K))
        for op in (A_op, M):
            asym = abs(float(jnp.vdot(u, op(v)) - jnp.vdot(v, op(u))))
            assert asym / (float(jnp.linalg.norm(u)) * float(jnp.linalg.norm(op(v)))) < 1e-10


def test_compiled_kernels_reused():
    traces = {"n": 0}

    def scaled_local_update(eps_field, state, scale):
        traces["n"] += 1      # Python side effect: runs when TRACED, not when called
        C = C_field * scale[None, None, None, None, :]
        return jnp.einsum("ijklm,klm->ijm", C, eps_field), C, state

    rng = np.random.default_rng(1)
    kern = build_newton_kernels(n, scaled_local_update, maxiter_lin=2000)
    scales = (jnp.ones(Nv), jnp.asarray(rng.uniform(0.3, 1.0, Nv)), jnp.asarray(rng.uniform(0.3, 1.0, Nv)))
    traces_after = []
    for scale in scales:
        eps, _, _, converged, _ = solve_displacement_based_nonlinear(
            n, xi_flat, eps_bar, scaled_local_update, state_init=None,
            toler_lin=1e-10, maxiter_lin=2000, toler_nr=1e-10, maxiter_nr=10,
            local_args=(scale,), kernels=kern)
        eps_ref, _, _, _, status_ref = solve_displacement_based(
            n, C_field * scale[None, None, None, None, :], xi_flat, eps_bar, NO_CONTROL,
            jnp.zeros((3, 3)), toler_lin=1e-10, maxiter_lin=2000)
        traces_after.append(traces["n"])
        assert converged and bool(status_ref.converged)
        assert float(jnp.max(jnp.abs(eps - eps_ref))) < 1e-8
    assert traces_after[0] >= 1
    assert traces_after[-1] == traces_after[0], f"local_update was retraced: {traces_after}"

    for bad in (dict(maxiter_lin=7), dict(control=MASKS[0])):
        kw: dict[str, Any] = dict(toler_lin=1e-10, maxiter_lin=2000, toler_nr=1e-10, maxiter_nr=10,
                  local_args=(scales[0],), kernels=kern)
        kw.update(bad)
        with pytest.raises(ValueError):
            solve_displacement_based_nonlinear(n, xi_flat, eps_bar, scaled_local_update, None, **kw)
    with pytest.raises(ValueError):
        solve_displacement_based_nonlinear(n, xi_flat, eps_bar, linear_local_update, None, kernels=kern,
                                           maxiter_lin=2000)


def test_last_correction_is_tested():
    kw: dict[str, Any] = dict(toler_lin=1e-10, maxiter_lin=2000, toler_nr=1e-6)
    _, _, _, conv_full, n_full = solve_displacement_based_nonlinear(
        n, xi_flat, eps_bar_large, plastic_local_update, state0, maxiter_nr=50, **kw)
    k_corr = n_full - 1          # iteration n_full only tested the residual and stopped
    assert conv_full and k_corr >= 2, "needs a solve that takes several corrections"
    *_, conv, n_it, res = solve_displacement_based_nonlinear(
        n, xi_flat, eps_bar_large, plastic_local_update, state0, maxiter_nr=k_corr, return_residual=True, **kw)
    assert conv and n_it == k_corr and res < 1e-6
    *_, conv_short, _, res_short = solve_displacement_based_nonlinear(
        n, xi_flat, eps_bar_large, plastic_local_update, state0, maxiter_nr=k_corr - 1,
        return_residual=True, **kw)
    assert (not conv_short) and res_short >= 1e-6, "one correction fewer must still fail"


def test_state_on_failure():
    kw: dict[str, Any] = dict(toler_lin=1e-10, maxiter_lin=2000, toler_nr=1e-10, maxiter_nr=1)
    eps, _, state, conv, _ = solve_displacement_based_nonlinear(
        n, xi_flat, eps_bar_large, plastic_local_update, state0, **kw)
    eps_t, sigma_t, state_t, conv_t, _ = solve_displacement_based_nonlinear(
        n, xi_flat, eps_bar_large, plastic_local_update, state0, state_on_failure="trial", **kw)
    assert not conv and not conv_t, "needs a failed solve"
    assert state[0] is state0[0] and state[1] is state0[1], "default must hand back state_init"
    sigma_ref, _, (eps_p_ref, alpha_ref) = plastic_local_update(eps_t, state0)
    assert float(jnp.max(alpha_ref)) > 0.0, "vacuous if nothing yielded"
    assert float(jnp.max(jnp.abs(sigma_t - sigma_ref))) < 1e-10 * float(jnp.max(jnp.abs(sigma_ref)))
    assert float(jnp.max(jnp.abs(state_t[0] - eps_p_ref))) < 1e-14
    assert float(jnp.max(jnp.abs(state_t[1] - alpha_ref))) < 1e-14
    assert float(jnp.max(jnp.abs(eps - eps_t))) == 0.0, "the returned strain must not depend on the option"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
