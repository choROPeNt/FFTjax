"""
Fourier-Galerkin projector (operators.galerkin) and the frequency operators'
closed form.

1-5. The dense projector build_galerkin_projection_operator is major/minor
     symmetric, zero at DC, idempotent, keeps compatible fields sym(n ⊗ v) and
     annihilates n-orthogonal ones (the properties of notes/FOURIER_GALERKIN.md).
6.   mixed_bc.apply_dc_identity: zero control is a no-op, otherwise the DC bin
     becomes control * sym(x) and the patched operator stays self-adjoint.
7.   GalerkinProjector / GreenOperatorBasic / GreenOperatorWillot (closed form
     from n_hat) match the dense tensors on complex, non-symmetric fields.
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import sys
sys.path.insert(0, "src")

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)
import jax.numpy as jnp
import numpy as np
import pytest

from fftjax.materialmodels.tensors import is_major_symmetric, is_minor_symmetric
from fftjax.operators.galerkin import GalerkinProjector, build_galerkin_projection_operator
from fftjax.operators.general_functions import ddot42
from fftjax.operators.green import GreenOperatorBasic, GreenOperatorWillot, build_freq_grid, build_green_operator
from fftjax.solvers.elliptic.vector.mixed_bc import _ZERO_CONTROL, apply_dc_identity

n = (6, 5, 4)
L = (1.0, 1.0, 1.0)
xi_flat = build_freq_grid(n, L)
G = build_galerkin_projection_operator(xi_flat, scheme='standard')
xi_sq = np.asarray(jnp.sum(xi_flat ** 2, axis=0))
nonzero_idx = np.flatnonzero(xi_sq > 0)
dc_idx = np.flatnonzero(xi_sq == 0)


def test_symmetry():
    for i in nonzero_idx:
        assert is_major_symmetric(G[..., i]), f"voxel {i}: major symmetry"
        assert is_minor_symmetric(G[..., i]), f"voxel {i}: minor symmetry"


def test_zero_at_dc():
    assert list(dc_idx) == [0]
    assert float(jnp.max(jnp.abs(G[..., 0]))) == 0.0


def test_idempotent():
    GG = jnp.einsum('ijmnN,mnklN->ijklN', G, G)
    assert float(jnp.max(jnp.abs(GG - G))) < 1e-8


def test_keeps_compatible_annihilates_incompatible():
    v = jnp.array([1.3, -0.7, 2.1])
    for i in nonzero_idx:
        n_hat = xi_flat[:, i] / jnp.linalg.norm(xi_flat[:, i])
        A = 0.5 * (jnp.outer(n_hat, v) + jnp.outer(v, n_hat))            # compatible
        assert float(jnp.max(jnp.abs(jnp.einsum('ijkl,kl->ij', G[..., i], A) - A))) < 1e-8
        ref = jnp.array([1.0, 0.0, 0.0]) if abs(float(n_hat[0])) < 0.9 else jnp.array([0.0, 1.0, 0.0])
        a = jnp.cross(n_hat, ref)
        a = a / jnp.linalg.norm(a)
        b = jnp.cross(n_hat, a)
        B = 0.5 * (jnp.outer(a, b) + jnp.outer(b, a))                    # n-orthogonal
        assert float(jnp.max(jnp.abs(jnp.einsum('ijkl,kl->ij', G[..., i], B)))) < 1e-8


def test_apply_dc_identity():
    rng = np.random.default_rng(0)
    op_g = GalerkinProjector(n, L, scheme='standard')
    shape = (3, 3, G.shape[-1])
    xr = jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape))
    out = op_g(xr)
    assert jnp.array_equal(apply_dc_identity(out, xr, _ZERO_CONTROL), out)

    control = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    patched = apply_dc_identity(out, xr, control)
    assert jnp.array_equal(patched[..., 1:], out[..., 1:])
    x0_sym = 0.5 * (xr[:, :, 0] + xr[:, :, 0].T)
    assert jnp.allclose(patched[:, :, 0], jnp.asarray(control) * x0_sym)
    assert jnp.allclose(apply_dc_identity(out, xr, ((1, 1, 1),) * 3)[:, :, 0], x0_sym)

    yr = jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape))
    lhs = jnp.sum(apply_dc_identity(op_g(xr), xr, control) * jnp.conj(yr))
    rhs = jnp.sum(xr * jnp.conj(apply_dc_identity(op_g(yr), yr, control)))
    assert abs(lhs - rhs) < 1e-10 * abs(lhs)


@pytest.mark.parametrize("scheme", ["standard", "rotated"])
def test_closed_form_matches_dense(scheme):
    L7, n7 = (1.0, 2.0, 0.7), (8, 6, 5)                # odd and even dims
    xi7 = build_freq_grid(n7, L7)
    dx7 = tuple(Li / ni for Li, ni in zip(L7, n7))
    rng = np.random.default_rng(0)
    x7 = jnp.asarray(rng.normal(size=(3, 3, xi7.shape[1])) + 1j * rng.normal(size=(3, 3, xi7.shape[1])))

    Gd = build_galerkin_projection_operator(xi7, scheme=scheme, dx=dx7)
    op = GalerkinProjector(n7, L7, scheme=scheme)
    assert float(jnp.max(jnp.abs(op(x7) - ddot42(Gd, x7)))) < 1e-12
    assert jnp.allclose(op.dense(), Gd, atol=1e-14)

    Gd = build_green_operator(xi7, 3.1, 1.7, scheme=scheme, dx=dx7)
    op = GreenOperatorBasic(n7, L7, 3.1, 1.7) if scheme == 'standard' else GreenOperatorWillot(n7, L7, 3.1, 1.7, dx7)
    assert float(jnp.max(jnp.abs(op(x7) - ddot42(Gd, x7)))) < 1e-12
    assert jnp.allclose(op.dense(), Gd)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
