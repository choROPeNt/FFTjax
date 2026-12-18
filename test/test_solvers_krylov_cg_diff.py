"""
Differentiable CG variants in solvers.krylov.cg.

A. cg_solve_diff (custom_linear_solve, implicit differentiation) on a
   non-symmetric invertible system matches the dense gradient: regression for
   jax.scipy.sparse.linalg.cg assuming symmetry whenever b is real. The loss is
   dot(w, x), not sum(x**2), which would hide a wrong adjoint
   (x.T A^-1 x == x.T A^-T x for any A).
B. The Green's operator is exactly zero at DC, so the strain-based A_op is
   singular: the reason cg_solve_diff is unsafe for this project's solvers
   (see its docstring).
C. cg_solve_scan on the real heterogeneous Lippmann-Schwinger operator:
   reverse mode, forward mode and central finite difference agree.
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

from fftjax.generation.rve import make_square_composite_rve
from fftjax.materialmodels.stiffness import PhaseStiffness
from fftjax.operators.green import GreenOperatorWillot
from fftjax.operators.projection import Gamma0Operator
from fftjax.solvers.krylov.cg import cg_solve_diff, cg_solve_scan


@pytest.mark.parametrize("eps", [0.0, 0.02, 0.05])
def test_cg_solve_diff_non_symmetric(eps):
    rng = np.random.RandomState(1)
    n = 10
    S = rng.randn(n, n)
    S = S + S.T + n * np.eye(n)
    K = rng.randn(n, n)
    K = K - K.T
    b, w = jnp.array(rng.randn(n)), jnp.array(rng.randn(n))

    def A(theta):
        return jnp.array(S + eps * K) + theta * jnp.eye(n)

    def loss_cg(theta):
        x, _ = cg_solve_diff(lambda v: A(theta) @ v, b, jnp.zeros_like(b), tol=1e-12, maxiter=1000)
        return jnp.dot(w, x)

    def loss_dense(theta):
        return jnp.dot(w, jnp.linalg.solve(A(theta), b))

    g_cg, g_dense = jax.grad(loss_cg)(0.3), jax.grad(loss_dense)(0.3)
    assert abs(float(g_cg) - float(g_dense)) / abs(float(g_dense)) < 1e-8


def test_green_operator_singular_at_dc():
    n, L = (4, 4, 2), (1.0, 1.0, 1.0)
    G = GreenOperatorWillot(n, L, 1.0, 1.0, tuple(Li / ni for Li, ni in zip(L, n))).dense()
    assert float(jnp.linalg.norm(G[..., 0])) == 0.0


def test_cg_solve_scan_gradients_on_lippmann_schwinger():
    phase_np, n, L, _ = make_square_composite_rve(phi=0.5, r_fiber=0.005, dx=0.0002, N_min=32, nz=10)
    Nv = int(np.prod(n))
    dx = tuple(Li / ni for Li, ni in zip(L, n))
    phase = jnp.array(phase_np.reshape(-1))
    eps_bar = jnp.array([[0.0, 1.0e-3, 0.0], [1.0e-3, 0.0, 0.0], [0.0, 0.0, 0.0]])
    I2 = jnp.eye(3)

    def isotropic(E, nu):          # LinearElasticIsotropic takes no traced E
        lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
        C4 = (lam * jnp.einsum('ij,kl->ijkl', I2, I2)
              + mu * (jnp.einsum('ik,jl->ijkl', I2, I2) + jnp.einsum('il,jk->ijkl', I2, I2)))
        return C4, lam, mu

    C_m, lam_m, mu_m = isotropic(3.0e3, 0.35)

    def mean_tau_xy(E_fiber):
        C_f, lam_f, mu_f = isotropic(E_fiber, 0.20)
        C = PhaseStiffness.from_tensors([C_m, C_f], phase)
        lam0, mu0 = 0.5 * (lam_m + lam_f), 0.5 * (mu_m + mu_f)
        gamma0 = Gamma0Operator(n, GreenOperatorWillot(n, L, lam0, mu0, dx))

        def A_op(v):
            return gamma0(C.apply(v.reshape(3, 3, Nv))).reshape(-1)

        eps0 = jnp.broadcast_to(eps_bar[:, :, None], (3, 3, Nv))
        b = -gamma0(C.apply(eps0)).reshape(-1)
        delta, _ = cg_solve_scan(A_op, b, jnp.zeros_like(b), 1e-6, 100)
        return jnp.mean(C.apply(eps0 + delta.reshape(3, 3, Nv))[1, 0])

    E0 = 70.0e3
    g_rev = jax.grad(mean_tau_xy)(E0)
    _, g_fwd = jax.jvp(mean_tau_xy, (E0,), (1.0,))
    g_fd = (mean_tau_xy(E0 + 1.0) - mean_tau_xy(E0 - 1.0)) / 2.0
    assert abs(float(g_rev) - float(g_fwd)) / abs(float(g_fwd)) < 1e-6
    assert abs(float(g_fd) - float(g_fwd)) / abs(float(g_fwd)) < 1e-3


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
