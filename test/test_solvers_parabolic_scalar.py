"""
Standalone test for solvers/parabolic/scalar.py -- the backward-Euler step
of the transient scalar transport equation c du'/dt + div(-K grad u) = s.

Checks
------
1. Homogeneous medium, one Fourier mode: backward Euler damps it by exactly
   1/(1 + dt k xi^2 / c) per step (the FFT derivative is exact for a
   resolved mode), so ten steps match that to round-off.
2. A uniform source raises the mean by s dt / c per step.
3. Heterogeneous laminate under a macroscopic gradient: after many long
   steps the gradient and flux are the steady solve_scalar_transport ones,
   and the stored quantity int c u' stays at its initial value (no source).
4. BackwardEulerScalarSolver.step returns an EllipticSolution with u' as
   ``potential`` and a SolveStatus.
5. No Nyquist checkerboard: a sharp-edged source keeps the highest
   (Nyquist) Fourier bin of u' at zero over many steps; without the
   right-hand-side projection it grows linearly in time.

Usage
-----
    python -m pytest test/test_solvers_parabolic_scalar.py
"""

import sys
sys.path.insert(0, "src")

import utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)
import jax.numpy as jnp
import numpy as np

from operators.green import build_freq_grid
from solvers.elliptic.scalar import solve_scalar_transport
from solvers.parabolic.scalar import BackwardEulerScalarSolver, solve_backward_euler_step
from solvers.types import EllipticSolution

n, L = (32, 16, 4), (2.0, 1.0, 0.25)
Nv = int(np.prod(n))
xi = build_freq_grid(n, L)
X = np.broadcast_to(((np.arange(n[0]) + 0.5) * L[0] / n[0])[:, None, None], n).reshape(-1)

k, c, dt = 3.0, 2.0, 0.01
K = jnp.broadcast_to(k * jnp.eye(3)[..., None], (3, 3, Nv))
cap = jnp.full(Nv, c)
zero = jnp.zeros(3)

# ── [1] one Fourier mode decays by the exact backward-Euler factor ──────────
u0 = jnp.asarray(np.sin(2 * np.pi * X / L[0]))
u = u0
for _ in range(10):
    u, *_, status = solve_backward_euler_step(n, K, cap, xi, zero, u, dt, toler_lin=1e-12)
    assert bool(status.converged)
exact = u0 / (1 + dt * k * (2 * np.pi / L[0]) ** 2 / c) ** 10
err = float(jnp.max(jnp.abs(u - exact)))
assert err < 1e-12, f"decay mode error {err:.3e}"
print(f"[1] decay mode, 10 steps: max error {err:.1e} -- PASSED")

# ── [2] uniform source -> mean rises by s dt / c per step ───────────────────
u = jnp.zeros(Nv)
for _ in range(5):
    u, *_ = solve_backward_euler_step(n, K, cap, xi, zero, u, dt, source=4.0, toler_lin=1e-12)
assert abs(float(jnp.mean(u)) - 4.0 * 5 * dt / c) < 1e-12, float(jnp.mean(u))
print("[2] uniform source: mean rise s t / c -- PASSED")

# ── [3] heterogeneous: long steps reach the steady solution, int c u' kept ──
layer = jnp.asarray(np.indices(n).reshape(3, -1)[0] < n[0] // 2)
K_h = jnp.where(layer[None, None, :], (k * jnp.eye(3))[..., None], (0.5 * jnp.eye(3))[..., None])
cap_h = jnp.where(layer, 2.0, 1.0)
grad_bar = jnp.array([1.0, 0.0, 0.0])
u = jnp.zeros(Nv)
for _ in range(40):
    u, grad, flux, _, _ = solve_backward_euler_step(n, K_h, cap_h, xi, grad_bar, u, 10.0, toler_lin=1e-12)
grad_s, flux_s, *_ = solve_scalar_transport(n, K_h, xi, grad_bar, toler_lin=1e-12)
assert float(jnp.max(jnp.abs(grad - grad_s))) < 1e-9
assert float(jnp.max(jnp.abs(flux - flux_s))) < 1e-9
assert abs(float(jnp.sum(cap_h * u))) < 1e-8, "no source: int c u' must stay 0"
print("[3] laminate: steady limit and conserved int c u' -- PASSED")

# ── [4] solver class wraps the step as an EllipticSolution ──────────────────
sol = BackwardEulerScalarSolver(n, xi, K_h, cap_h, toler_lin=1e-10).step(grad_bar, jnp.zeros(Nv), 0.1)
assert isinstance(sol, EllipticSolution) and sol.potential.shape == (Nv,)
assert bool(sol.converged) and int(sol.status.iterations) > 0
print("[4] BackwardEulerScalarSolver -- PASSED")

# ── [5] sharp source does not pump the undamped Nyquist bins ────────────────
src_sharp = jnp.where(layer, 1.0, 0.0) * jnp.asarray((np.indices(n).reshape(3, -1)[1] % 2).astype(float))
u = jnp.zeros(Nv)
for _ in range(50):
    u, *_ = solve_backward_euler_step(n, K_h, cap_h, xi, zero, u, dt, source=src_sharp, toler_lin=1e-12)
u_hat = np.abs(np.fft.fftn(np.asarray(u).reshape(n)))
nyq = u_hat[n[0] // 2, :, :].max() + u_hat[:, n[1] // 2, :].max()
assert nyq < 1e-9 * u_hat.max(), f"Nyquist content {nyq:.3e} vs max {u_hat.max():.3e}"
print(f"[5] Nyquist bins stay empty ({nyq:.1e}) -- PASSED")

print("\ntest_solvers_parabolic_scalar: all checks passed")
