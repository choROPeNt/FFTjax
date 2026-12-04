"""
problems.cure / materialmodels.cure: kinetics, eigenstrain mechanics, end to end.

1. DiBenedetto endpoints; RK4 cure integration converged in the substep.
2. Traction-free bilayer laminate with isotropic eigenstrains matches the
   exact solution (in-plane s_i = M_i (e - theta_i), M_i = E_i / (1 - nu_i),
   e = sum f M theta / sum f M, sigma_xx = 0).
3. Homogeneous body under a uniform eigenstrain: stress-free, eps = eps*.
4. RTM6 card on a one-fiber RVE, short cycle: stress-free until gelation,
   converged throughout, zero mean stress, fiber compressed after cool-down.

Usage
-----
    python -m pytest test/test_problems_cure.py
"""

import sys
sys.path.insert(0, "src")

import utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)
import jax.numpy as jnp
import numpy as np

from materialmodels.assembly import assemble_C_field
from materialmodels.cure.card import build_cure_materials, load_card
from materialmodels.cure.kinetics import DiBenedetto
from materialmodels.elastic.isotropic import LinearElasticIsotropic
from operators.green import build_freq_grid
from problems.cure import TRACTION_FREE, _incremental_elastic, cure_cycle, solve_cure
from problems.mechanics import solve_displacement_based_nonlinear

CARD = "configs/materials/rtm6_carbon.yaml"


def _eigen_solve(n, L, phase, materials, theta):
    Nv = int(np.prod(n))
    C = assemble_C_field(materials, jnp.asarray(phase))
    deps = jnp.asarray(theta)[phase][None, None, :] * jnp.eye(3)[:, :, None]
    zeros = jnp.zeros((3, 3, Nv))
    eps, sigma, _, ok, _ = solve_displacement_based_nonlinear(
        n, build_freq_grid(n, L), jnp.zeros((3, 3)), _incremental_elastic, (zeros, zeros),
        toler_lin=1e-10, toler_nr=1e-8, maxiter_nr=5, control=TRACTION_FREE,
        local_args=(C, deps))
    assert ok
    return np.asarray(eps), np.asarray(sigma)


def test_kinetics():
    tg = DiBenedetto(-11.0, 206.0, 0.435)
    assert np.isclose(float(tg(0.0)), -11.0) and np.isclose(float(tg(1.0)), 206.0)
    matrix, _ = build_cure_materials(load_card(CARD)[0])
    coarse = float(matrix.kinetics.advance(0.0, 120.0, 180.0, 3600.0, max_substep=10.0))
    fine = float(matrix.kinetics.advance(0.0, 120.0, 180.0, 3600.0, max_substep=1.0))
    assert 0.3 < fine < 1.0 and abs(coarse - fine) < 1e-6


def test_laminate_exact():
    n, L = (16, 2, 2), (1.0, 0.125, 0.125)
    phase = (np.arange(16) < 6).astype(int).repeat(4)       # x-major flat order: 6/16 phase 1
    mats = [LinearElasticIsotropic(3000.0, 0.35), LinearElasticIsotropic(20000.0, 0.25)]
    theta = np.array([-0.01, 0.002])
    eps, sigma = _eigen_solve(n, L, phase, mats, theta)

    f = np.array([np.mean(phase == 0), np.mean(phase == 1)])
    M = np.array([m.E / (1.0 - m.nu) for m in mats])
    e = np.sum(f * M * theta) / np.sum(f * M)
    s = M * (e - theta)
    for i in (0, 1):
        sel = phase == i
        assert np.allclose(sigma[1, 1, sel], s[i], rtol=1e-6, atol=1e-6)
        assert np.allclose(sigma[2, 2, sel], s[i], rtol=1e-6, atol=1e-6)
        assert np.allclose(sigma[0, 0, sel], 0.0, atol=1e-6 * abs(s).max())
    assert np.allclose(eps[1, 1].mean(), e, rtol=1e-8)


def test_homogeneous_stress_free():
    n, L = (8, 8, 1), (1.0, 1.0, 0.125)
    phase = np.zeros(64, int)
    eps, sigma = _eigen_solve(n, L, phase, [LinearElasticIsotropic(3000.0, 0.35)], np.array([0.004]))
    assert np.abs(sigma).max() < 1e-8
    assert np.allclose(eps, 0.004 * np.eye(3)[:, :, None], atol=1e-12)


def test_cure_rve_end_to_end():
    n = (16, 16, 1)
    L = (0.016, 0.016, 0.001)
    x, y = np.meshgrid((np.arange(16) + 0.5) / 16, (np.arange(16) + 0.5) / 16, indexing="ij")
    phase = (((x - 0.5) ** 2 + (y - 0.5) ** 2) < 0.35 ** 2).astype(int).reshape(-1)
    matrix, fiber = build_cure_materials(load_card(CARD)[0])
    times, temps = cure_cycle(120.0, [{"ramp_to": 180.0, "rate": 2.0}, {"hold": 120.0, "dt": 20.0},
                                      {"ramp_to": 25.0, "rate": 10.0}], dt=5.0)
    results = solve_cure(n, L, jnp.asarray(phase), matrix, fiber, times, temps, T_start=120.0)

    assert len(results) == len(times) and all(bool(r.solution.converged) for r in results)
    for r in results:
        if r.solution.macroscopic()["alpha"] <= matrix.alpha_gel:
            assert float(jnp.abs(r.solution.sigma).max()) == 0.0
    final = results[-1].solution
    sigma = np.asarray(final.sigma)
    assert np.abs(sigma.mean(axis=-1)).max() < 1e-6 * np.abs(sigma).max()
    hydro_fiber = np.trace(sigma[:, :, phase == 1]).mean() / 3.0
    assert hydro_fiber < -1.0                                   # MPa, compressed by the shrinking matrix


def test_cure_rve_heat_mean_temperature_bc():
    """RVE heat with cure heat: the capacity-weighted mean of theta stays 0 (the
    mean temperature is the prescribed one), the cure heat makes a small but
    nonzero spread, and the stress matches the uniform-temperature run."""
    from materialmodels.cure.card import build_cure_thermal
    from problems.cure import RVEHeat
    n = (16, 16, 1)
    L = (0.016, 0.016, 0.001)
    x, y = np.meshgrid((np.arange(16) + 0.5) / 16, (np.arange(16) + 0.5) / 16, indexing="ij")
    phase = (((x - 0.5) ** 2 + (y - 0.5) ** 2) < 0.35 ** 2).astype(int).reshape(-1)
    values = load_card(CARD)[0]
    matrix, fiber = build_cure_materials(values)
    resin, fiber_th = build_cure_thermal(values, matrix.tg)
    heat = RVEHeat(n, tuple(v * 1e-3 for v in L), jnp.asarray(phase), resin, fiber_th,
                   fiber.elastic.fiber_dir)
    times, temps = cure_cycle(120.0, [{"ramp_to": 180.0, "rate": 2.0}, {"hold": 60.0, "dt": 20.0},
                                      {"ramp_to": 25.0, "rate": 10.0}], dt=5.0)
    hot = solve_cure(n, L, jnp.asarray(phase), matrix, fiber, times, temps, T_start=120.0, heat=heat)
    flat = solve_cure(n, L, jnp.asarray(phase), matrix, fiber, times, temps, T_start=120.0)

    spreads = []
    for r, T_bar in zip(hot, temps):
        sol = r.solution
        assert bool(sol.converged)
        T = np.asarray(sol.T)
        c = np.where(phase > 0, fiber_th["density"] * fiber_th["cp"],
                     resin.density * np.asarray(resin.specific_heat(np.asarray(sol.alpha), T)))
        spreads.append(T.max() - T.min())
        assert abs(np.mean(T) - T_bar) < 1e-3          # mean ~ prescribed (exact in <c theta>)
    assert 0.0 < max(spreads) < 0.1                    # micro-scale: millikelvin, not kelvin
    s_hot, s_flat = np.asarray(hot[-1].solution.sigma), np.asarray(flat[-1].solution.sigma)
    assert np.abs(s_hot - s_flat).max() < 1e-2 * np.abs(s_flat).max()


# ── part scale (problems.cure_part) ─────────────────────────────────────────

def _const_resin(tg, k, c, rho=1000.0, H=400.0):
    """ResinThermal with constant c_p [J/(g K)] and K [W/(m K)]."""
    from materialmodels.cure.thermal import ResinThermal
    return ResinThermal(tg, rho, H, Crub=c, CrubT=0.0, Crub_a=0.0, Cglass=c, CglassT=0.0,
                        Cw=0.5, sigma=0.0, sigmaT=0.0, theta=0.0, beta=1.0 / k, gamma=0.0)


def test_part_conduction_matches_slab_series():
    """No reaction (alpha = 1): mid-plane after a mould step matches the Fourier series."""
    from problems.cure_part import solve_through_thickness
    matrix, _ = build_cure_materials(load_card(CARD)[0])
    k, c, rho, h = 0.2, 1.5, 1000.0, 0.01
    resin = _const_resin(matrix.tg, k, c, rho)
    t_end = 600.0
    H = solve_through_thickness(matrix.kinetics, resin, {"density": 1.0, "cp": 1.0}, 0.0,
                                (np.array([0.0, 1.0]), np.array([0.0, 1.0])), h,
                                [0.5, t_end], [100.0, 100.0], T_start=20.0, alpha_start=1.0,
                                n_z=81, dt=0.5)
    kappa = k / (rho * c * 1e3)
    i = np.searchsorted(H.t, 300.0)
    theta = sum(4 / (m * np.pi) * np.sin(m * np.pi / 2) * np.exp(-(m * np.pi) ** 2 * kappa * (H.t[i] - 0.5) / h ** 2)
                for m in range(1, 200, 2))
    T_exact = 100.0 + (20.0 - 100.0) * theta
    assert abs(H.T[i, 40] - T_exact) < 0.01 * 80.0


def test_part_adiabatic_energy_balance():
    """Insulating resin: the mid-plane rise is exactly H_vol * dalpha / (rho c)."""
    from problems.cure_part import solve_through_thickness
    matrix, _ = build_cure_materials(load_card(CARD)[0])
    c, rho, Hr = 2.0, 1100.0, 450.0
    resin = _const_resin(matrix.tg, 1e-12, c, rho, Hr)
    H = solve_through_thickness(matrix.kinetics, resin, {"density": 1.0, "cp": 1.0}, 0.0,
                                (np.array([0.0, 1.0]), np.array([0.0, 1.0])), 0.01,
                                [1800.0], [140.0], T_start=140.0, n_z=21, dt=2.0)
    dT = H.T[-1, 10] - 140.0
    d_alpha = H.alpha[-1, 10] - 0.0
    assert d_alpha > 0.05
    assert np.isclose(dT, rho * Hr * 1e3 * d_alpha / (rho * c * 1e3), rtol=1e-6)
