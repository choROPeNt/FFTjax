"""
solvers/parabolic/scalar.py: backward-Euler step of c du'/dt + div(-K grad u) = s.

1. One Fourier mode decays by exactly 1/(1 + dt k xi^2 / c) per step.
2. A uniform source raises the mean by s dt / c per step.
3. Laminate under a macroscopic gradient: long steps reach the steady
   solve_scalar_transport solution, and int c u' stays 0 without source.
4. BackwardEulerScalarSolver.step returns an EllipticSolution (u' as potential).
5. A sharp source leaves the Nyquist bins of u' empty (no checkerboard growth).
"""

import sys
sys.path.insert(0, "src")

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)
import jax.numpy as jnp
import numpy as np
import pytest

from fftjax.operators.green import build_freq_grid
from fftjax.solvers.elliptic.scalar import solve_scalar_transport
from fftjax.solvers.parabolic.scalar import BackwardEulerScalarSolver, solve_backward_euler_step
from fftjax.solvers.types import EllipticSolution

n, L = (32, 16, 4), (2.0, 1.0, 0.25)
Nv = int(np.prod(n))
xi = build_freq_grid(n, L)
X = np.broadcast_to(((np.arange(n[0]) + 0.5) * L[0] / n[0])[:, None, None], n).reshape(-1)

k, c, dt = 3.0, 2.0, 0.01
K = jnp.broadcast_to(k * jnp.eye(3)[..., None], (3, 3, Nv))
cap = jnp.full(Nv, c)
zero = jnp.zeros(3)

layer = jnp.asarray(np.indices(n).reshape(3, -1)[0] < n[0] // 2)
K_h = jnp.where(layer[None, None, :], (k * jnp.eye(3))[..., None], (0.5 * jnp.eye(3))[..., None])
cap_h = jnp.where(layer, 2.0, 1.0)
grad_bar = jnp.array([1.0, 0.0, 0.0])


def test_fourier_mode_decay():
    u0 = jnp.asarray(np.sin(2 * np.pi * X / L[0]))
    u = u0
    for _ in range(10):
        u, *_, status = solve_backward_euler_step(n, K, cap, xi, zero, u, dt, toler_lin=1e-12)
        assert bool(status.converged)
    exact = u0 / (1 + dt * k * (2 * np.pi / L[0]) ** 2 / c) ** 10
    assert float(jnp.max(jnp.abs(u - exact))) < 1e-12


def test_uniform_source_raises_mean():
    u = jnp.zeros(Nv)
    for _ in range(5):
        u, *_ = solve_backward_euler_step(n, K, cap, xi, zero, u, dt, source=4.0, toler_lin=1e-12)
    assert abs(float(jnp.mean(u)) - 4.0 * 5 * dt / c) < 1e-12


def test_laminate_reaches_steady_state():
    u = jnp.zeros(Nv)
    for _ in range(39):
        u, *_ = solve_backward_euler_step(n, K_h, cap_h, xi, grad_bar, u, 10.0, toler_lin=1e-12)
    u, grad, flux, _, _ = solve_backward_euler_step(n, K_h, cap_h, xi, grad_bar, u, 10.0, toler_lin=1e-12)
    grad_s, flux_s, *_ = solve_scalar_transport(n, K_h, xi, grad_bar, toler_lin=1e-12)
    assert float(jnp.max(jnp.abs(grad - grad_s))) < 1e-9
    assert float(jnp.max(jnp.abs(flux - flux_s))) < 1e-9
    assert abs(float(jnp.sum(cap_h * u))) < 1e-8, "no source: int c u' must stay 0"


def test_solver_class_returns_elliptic_solution():
    sol = BackwardEulerScalarSolver(n, xi, K_h, cap_h, toler_lin=1e-10).step(grad_bar, jnp.zeros(Nv), 0.1)
    assert isinstance(sol, EllipticSolution) and sol.potential is not None and sol.potential.shape == (Nv,)
    assert bool(sol.converged) and int(sol.status.iterations) > 0


def test_sharp_source_leaves_nyquist_empty():
    src = jnp.where(layer, 1.0, 0.0) * jnp.asarray((np.indices(n).reshape(3, -1)[1] % 2).astype(float))
    u = jnp.zeros(Nv)
    for _ in range(50):
        u, *_ = solve_backward_euler_step(n, K_h, cap_h, xi, zero, u, dt, source=src, toler_lin=1e-12)
    u_hat = np.abs(np.fft.fftn(np.asarray(u).reshape(n)))
    nyq = u_hat[n[0] // 2, :, :].max() + u_hat[:, n[1] // 2, :].max()
    assert nyq < 1e-9 * u_hat.max()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
