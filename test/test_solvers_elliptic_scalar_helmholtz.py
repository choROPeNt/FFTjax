"""
solvers.elliptic.scalar.solve_damage_helmholtz_cg (homogeneous Gc) in isolation;
the per-voxel Gc variant is checked in test_solvers_elliptic_scalar_distributed.py.

1. Uniform driving force L: d = 2L / (Gc/l0 + 2L) exactly.
2. Crack-line L: converges, and re-solving with L = 0 never lowers d.
3. The 1/e half-width of the damage profile grows with l0 (a trend only: on
   the 0.2 mm grid the small-l0 profiles span ~2 cells, too coarse for ratios).
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import sys
sys.path.insert(0, "src")

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fftjax.operators.green import build_freq_grid
from fftjax.solvers.elliptic.scalar import solve_damage_helmholtz_cg

jax.config.update("jax_enable_x64", True)

n = (250, 250, 1)
L = (50.0, 50.0, 0.2)   # mm
Nv = int(np.prod(n))
xi_flat = build_freq_grid(n, L)
Gc = 2.7e-3             # Schneider & Kästner (2024), MPa·mm
j_crack = n[1] // 2


def _crack_line(value):
    ms = np.zeros(n)
    ms[20:60, j_crack, :] = value
    return jnp.array(ms.ravel())


def test_uniform_driving_force():
    l0, d_target = 1.0, 0.4
    L0 = d_target * (Gc / l0) / (2.0 * (1.0 - d_target))
    d, status = solve_damage_helmholtz_cg(jnp.full((Nv,), L0), xi_flat, n, l0, Gc, jnp.zeros(Nv),
                                          toler_lin=1e-10, maxiter_lin=500)
    assert bool(status.converged)
    d_exact = 2.0 * L0 / (Gc / l0 + 2.0 * L0)
    assert abs(float(jnp.mean(d)) - d_exact) / d_exact < 1e-6


def test_crack_line_irreversible():
    l0 = 1.0
    d, status = solve_damage_helmholtz_cg(_crack_line(Gc / (2.0 * l0)), xi_flat, n, l0, Gc, jnp.zeros(Nv),
                                          toler_lin=1e-8, maxiter_lin=500)
    assert bool(status.converged)
    d_again, _ = solve_damage_helmholtz_cg(jnp.zeros(Nv), xi_flat, n, l0, Gc, d, toler_lin=1e-8, maxiter_lin=500)
    assert bool(jnp.all(d_again >= d - 1e-12))


def test_half_width_grows_with_l0():
    r = np.abs(np.linspace(0.0, L[1], n[1], endpoint=False) - L[1] * j_crack / n[1])
    widths = []
    for l0 in (0.5, 1.0, 2.0, 4.0):
        d, status = solve_damage_helmholtz_cg(_crack_line(Gc / l0), xi_flat, n, l0, Gc, jnp.zeros(Nv),
                                              toler_lin=1e-8, maxiter_lin=500)
        assert bool(status.converged)
        profile = np.asarray(d).reshape(n)[40, :, 0]
        widths.append(float(r[profile / profile[j_crack] > np.exp(-1.0)].max()))
    assert all(b > a for a, b in zip(widths, widths[1:])), widths


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
