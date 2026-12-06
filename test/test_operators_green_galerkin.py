"""
Standalone test for operators.galerkin.build_galerkin_projection_operator --
the reference-medium-free Fourier-Galerkin compatibility projector.

Six checks
----------
1. Major symmetry: Gs_ijkl == Gs_klij.
2. Minor symmetry: Gs_ijkl == Gs_jikl == Gs_ijlk.
3. Zero at the DC frequency (xi = 0).
4. Idempotency: Gs : Gs == Gs (a true projector).
5. Fixed-point / annihilation: a compatible field sym(n_hat outer v) is left
   unchanged by the projection; an n_hat-orthogonal (incompatible) field is
   projected to zero.
6. solvers.elliptic.vector.mixed_bc.apply_dc_identity: control=all-zero is a
   strict no-op; a nonzero control leaves every non-DC voxel untouched and
   sets the DC voxel to control * sym(x); the patched operator stays self-adjoint.
7. GalerkinProjector / GreenOperatorBasic / GreenOperatorWillot (closed form
   from n_hat) match the dense tensors on complex, non-symmetric fields.

These are the exact properties verified with plain numpy before this
operator was implemented (see notes/FOURIER_GALERKIN.md) -- this ports that
check onto jax.numpy against the actual production function, for a handful
of frequencies from a real build_freq_grid grid rather than one hand-picked
direction.

Usage
-----
    python test/test_operators_green_galerkin.py
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import sys
sys.path.insert(0, "src")

import utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)
import jax.numpy as jnp

import numpy as np

from materialmodels.tensors import is_major_symmetric, is_minor_symmetric
from operators.galerkin import GalerkinProjector, build_galerkin_projection_operator
from operators.general_functions import ddot42
from operators.green import GreenOperatorBasic, GreenOperatorWillot, build_freq_grid, build_green_operator
from solvers.elliptic.vector.mixed_bc import _ZERO_CONTROL, apply_dc_identity

n = (6, 5, 4)
rng = np.random.default_rng(0)
L = (1.0, 1.0, 1.0)
xi_flat = build_freq_grid(n, L)
G = build_galerkin_projection_operator(xi_flat, scheme='standard')

# ── 1/2. symmetry ────────────────────────────────────────────────────────────

# is_major_symmetric/is_minor_symmetric expect a single (3,3,3,3) tensor --
# check every non-DC voxel individually.
xi_sq = jnp.sum(xi_flat ** 2, axis=0)
nonzero_idx = [i for i in range(xi_sq.shape[0]) if float(xi_sq[i]) > 0]

for i in nonzero_idx:
    Gi = G[..., i]  # (3, 3, 3, 3)
    assert is_major_symmetric(Gi), f"voxel {i}: major symmetry failed"
    assert is_minor_symmetric(Gi), f"voxel {i}: minor symmetry failed"

print("[1] major symmetry: PASSED (all non-DC voxels)")
print("[2] minor symmetry: PASSED (all non-DC voxels)")

# ── 3. zero at DC ─────────────────────────────────────────────────────────────

dc_idx = [i for i in range(xi_sq.shape[0]) if float(xi_sq[i]) == 0]
assert len(dc_idx) == 1, "expected exactly one DC (xi=0) voxel on this grid"
G_dc = G[..., dc_idx[0]]
assert float(jnp.max(jnp.abs(G_dc))) == 0.0, "projector must be exactly zero at xi=0"
print("[3] zero at DC: PASSED")

# ── 4. idempotency ────────────────────────────────────────────────────────────

GG = jnp.einsum('ijmnN,mnklN->ijklN', G, G)
err_idem = float(jnp.max(jnp.abs(GG - G)))
print(f"[4] idempotency: max|G:G - G| = {err_idem:.3e}")
assert err_idem < 1e-8, f"projector must satisfy G:G == G: err={err_idem:.3e}"
print("[4] PASSED")

# ── 5. fixed-point on compatible fields, annihilation on incompatible ones ────

max_fixed_err = 0.0
max_annih_err = 0.0
for i in nonzero_idx:
    xi_i = xi_flat[:, i]
    n_hat = xi_i / jnp.linalg.norm(xi_i)

    v = jnp.array([1.3, -0.7, 2.1])  # arbitrary, fixed across voxels
    A = 0.5 * (jnp.outer(n_hat, v) + jnp.outer(v, n_hat))     # compatible: sym(n_hat outer v)
    GA = jnp.einsum('ijkl,kl->ij', G[..., i], A)
    max_fixed_err = max(max_fixed_err, float(jnp.max(jnp.abs(GA - A))))

    # build an orthonormal basis {a, b} of the plane orthogonal to n_hat
    ref = jnp.array([1.0, 0.0, 0.0]) if abs(float(n_hat[0])) < 0.9 else jnp.array([0.0, 1.0, 0.0])
    a = jnp.cross(n_hat, ref)
    a = a / jnp.linalg.norm(a)
    b = jnp.cross(n_hat, a)
    Bt = 0.5 * (jnp.outer(a, b) + jnp.outer(b, a))             # incompatible: n_hat-orthogonal
    GB = jnp.einsum('ijkl,kl->ij', G[..., i], Bt)
    max_annih_err = max(max_annih_err, float(jnp.max(jnp.abs(GB))))

print(f"[5] compatible field fixed-point: max err = {max_fixed_err:.3e}")
print(f"[5] incompatible field annihilated: max err = {max_annih_err:.3e}")
assert max_fixed_err < 1e-8, f"compatible field must be a fixed point: err={max_fixed_err:.3e}"
assert max_annih_err < 1e-8, f"incompatible field must be annihilated: err={max_annih_err:.3e}"
print("[5] PASSED")

# ── 6. apply_dc_identity (mixed-BC DC-bin patch) ─────────────────────────────

assert len(dc_idx) == 1 and dc_idx[0] == 0   # the DC bin is flat index 0

op_g = GalerkinProjector(n, L, scheme='standard')
xr = jnp.asarray(rng.normal(size=(3, 3, G.shape[-1])) + 1j * rng.normal(size=(3, 3, G.shape[-1])))
out = op_g(xr)
assert jnp.array_equal(apply_dc_identity(out, xr, _ZERO_CONTROL), out), "control=all-zero must be a strict no-op"

control = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
patched = apply_dc_identity(out, xr, control)
assert jnp.array_equal(patched[..., 1:], out[..., 1:]), "non-DC voxels must be untouched"
x0_sym = 0.5 * (xr[:, :, 0] + xr[:, :, 0].T)
assert jnp.allclose(patched[:, :, 0], jnp.asarray(control) * x0_sym), "DC bin must be control * sym(x)"

control_all = ((1, 1, 1), (1, 1, 1), (1, 1, 1))
assert jnp.allclose(apply_dc_identity(out, xr, control_all)[:, :, 0], x0_sym), "all-ones control: full sym identity"

yr = jnp.asarray(rng.normal(size=xr.shape) + 1j * rng.normal(size=xr.shape))
lhs = jnp.sum(apply_dc_identity(op_g(xr), xr, control) * jnp.conj(yr))
rhs = jnp.sum(xr * jnp.conj(apply_dc_identity(op_g(yr), yr, control)))
assert abs(lhs - rhs) < 1e-10 * abs(lhs), "patched operator must stay self-adjoint"

print("[6] apply_dc_identity: PASSED (no-op at zero control, control*sym(x) at DC, self-adjoint)")

# ── 7. closed-form operators == dense tensors ───────────────────────────────

L7 = (1.0, 2.0, 0.7)
n7 = (8, 6, 5)                                     # odd and even dims
xi7 = build_freq_grid(n7, L7)
dx7 = tuple(Li / ni for Li, ni in zip(L7, n7))
x7 = jnp.asarray(rng.normal(size=(3, 3, xi7.shape[1])) + 1j * rng.normal(size=(3, 3, xi7.shape[1])))
for scheme in ('standard', 'rotated'):
    Gd = build_galerkin_projection_operator(xi7, scheme=scheme, dx=dx7)
    op7 = GalerkinProjector(n7, L7, scheme=scheme)
    assert float(jnp.max(jnp.abs(op7(x7) - ddot42(Gd, x7)))) < 1e-12, f"galerkin {scheme}"
    assert jnp.allclose(op7.dense(), Gd, atol=1e-14), f"galerkin {scheme} dense()"
for cls, scheme in ((GreenOperatorBasic, 'standard'), (GreenOperatorWillot, 'rotated')):
    Gd = build_green_operator(xi7, 3.1, 1.7, scheme=scheme, dx=dx7)
    op7 = cls(n7, L7, 3.1, 1.7) if scheme == 'standard' else cls(n7, L7, 3.1, 1.7, dx7)
    assert float(jnp.max(jnp.abs(op7(x7) - ddot42(Gd, x7)))) < 1e-12, f"green {scheme}"
print("[7] closed form == dense tensor (Galerkin + Green, both schemes, complex non-symmetric x): PASSED")

print("\ntest_operators_green_galerkin: all checks passed")
