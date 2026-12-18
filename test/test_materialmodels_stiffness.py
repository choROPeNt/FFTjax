"""StiffnessField variants against the dense ``ddot42`` contraction."""

import sys
sys.path.insert(0, "src")

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np

from fftjax.materialmodels.elastic.isotropic import LinearElasticIsotropic
from fftjax.materialmodels.elastic.transverse_isotropic import TransverseIsotropic
from fftjax.materialmodels.stiffness import DenseStiffness, PhaseStiffness
from fftjax.materialmodels.tensors import (mandel_to_tensor2, mandel_to_tensor4, tensor2_to_mandel,
                                    tensor4_to_mandel)
from fftjax.operators.general_functions import ddot42

NV = 500


def _materials():
    return [
        LinearElasticIsotropic(E=3.5e3, nu=0.35),
        TransverseIsotropic(E_L=230e3, E_T=15e3, G_LT=24e3, nu_LT=0.2, nu_TT=0.3,
                            fiber_dir=jnp.array([1.0, 1.0, 0.0]) / jnp.sqrt(2.0)),
        LinearElasticIsotropic(E=72e3, nu=0.22),
    ]


def _setup(scale=False):
    key_p, key_e, key_s = jax.random.split(jax.random.PRNGKey(0), 3)
    C4s = [m.elastic_stiffness_tensor() for m in _materials()]
    phase = jax.random.randint(key_p, (NV,), 0, len(C4s))
    s = jax.random.uniform(key_s, (NV,), minval=0.1, maxval=1.0) if scale else None
    eps = jax.random.normal(key_e, (3, 3, NV))                   # deliberately non-symmetric
    return C4s, phase, s, eps


def test_mandel_roundtrip():
    C4s, _, _, eps = _setup()
    for C4 in C4s:
        np.testing.assert_allclose(mandel_to_tensor4(tensor4_to_mandel(C4)), C4, atol=1e-9)
        C6 = tensor4_to_mandel(C4)
        np.testing.assert_allclose(C6, C6.T, rtol=1e-12)
    sym = 0.5 * (eps + eps.transpose(1, 0, 2))
    np.testing.assert_allclose(mandel_to_tensor2(tensor2_to_mandel(eps)), sym, atol=1e-12)


def test_phase_stiffness_matches_dense():
    for scale in (False, True):
        C4s, phase, s, eps = _setup(scale)
        C_dense = jnp.stack(C4s, axis=-1)[..., phase]
        if s is not None:
            C_dense = C_dense * s
        C = PhaseStiffness.from_tensors(C4s, phase, s)
        ref = ddot42(C_dense, eps)
        np.testing.assert_allclose(C.apply(eps), ref, rtol=1e-12, atol=1e-9 * float(jnp.abs(ref).max()))
        np.testing.assert_allclose(C.mean(), jnp.mean(C_dense, axis=-1), rtol=1e-12, atol=1e-9)
        np.testing.assert_allclose(C.dense(), C_dense, rtol=1e-12, atol=1e-9)


def test_dense_stiffness_and_jit_pytree():
    C4s, phase, _, eps = _setup()
    C_dense = jnp.stack(C4s, axis=-1)[..., phase]
    apply = jax.jit(lambda C, e: C.apply(e))
    for C in (DenseStiffness(C_dense), PhaseStiffness.from_tensors(C4s, phase)):
        np.testing.assert_allclose(apply(C, eps), ddot42(C_dense, eps), rtol=1e-10, atol=1e-6)


def test_grad_wrt_C_stack():
    """Gradients flow through the per-phase matrices (autodiff use case)."""
    C4s, phase, _, eps = _setup()
    C = PhaseStiffness.from_tensors(C4s, phase)

    def energy_compact(C_stack):
        return 0.5 * jnp.sum(eps * PhaseStiffness(C_stack, phase).apply(eps))

    def energy_dense(C_stack):
        return 0.5 * jnp.sum(eps * ddot42(PhaseStiffness(C_stack, phase).dense(), eps))

    np.testing.assert_allclose(jax.grad(energy_compact)(C.C_stack),
                               jax.grad(energy_dense)(C.C_stack), rtol=1e-10)


def _minor(C):
    C = 0.5 * (C + C.transpose(1, 0, 2, 3))
    return 0.5 * (C + C.transpose(0, 1, 3, 2))


def test_mandel_algebra():
    """Inner product, identity, composition and inverse carry over to 6x6."""
    rng = np.random.default_rng(1)
    a, b = (0.5 * (x + x.T) for x in rng.normal(size=(2, 3, 3)))
    np.testing.assert_allclose(tensor2_to_mandel(a) @ tensor2_to_mandel(b), np.sum(a * b), rtol=1e-12)

    d = np.eye(3)
    I_sym = 0.5 * (np.einsum("ik,jl->ijkl", d, d) + np.einsum("il,jk->ijkl", d, d))
    np.testing.assert_allclose(tensor4_to_mandel(I_sym), np.eye(6), atol=1e-15)

    C, D = (_minor(x + x.transpose(2, 3, 0, 1)) for x in rng.normal(size=(2, 3, 3, 3, 3)))
    np.testing.assert_allclose(tensor4_to_mandel(np.einsum("ijmn,mnkl->ijkl", C, D)),
                               tensor4_to_mandel(C) @ tensor4_to_mandel(D), rtol=1e-10, atol=1e-12)

    C6 = tensor4_to_mandel(_materials()[1].elastic_stiffness_tensor())
    S6 = jnp.linalg.inv(C6)                                       # compliance in Mandel
    np.testing.assert_allclose(mandel_to_tensor4(S6 @ C6), I_sym, atol=1e-12)


def test_mandel_uneven_tangent():
    """d/deps_kl all on kl, none on lk (possible with jacfwd): sym(eps) still maps right."""
    rng = np.random.default_rng(2)
    C = _minor(rng.normal(size=(3, 3, 3, 3)))
    C_uneven = C.copy()
    for k, l in ((0, 1), (0, 2), (1, 2)):
        C_uneven[:, :, k, l] += C_uneven[:, :, l, k]
        C_uneven[:, :, l, k] = 0.0
    e = 0.5 * (lambda x: x + x.T)(rng.normal(size=(3, 3)))
    np.testing.assert_allclose(np.einsum("ijkl,kl->ij", C_uneven, e), np.einsum("ijkl,kl->ij", C, e))
    np.testing.assert_allclose(tensor4_to_mandel(C_uneven), tensor4_to_mandel(C), rtol=1e-12, atol=1e-12)


def test_mandel_float32_and_fields():
    C4 = _materials()[0].elastic_stiffness_tensor().astype(jnp.float32)
    assert tensor4_to_mandel(C4).dtype == jnp.float32
    assert mandel_to_tensor4(tensor4_to_mandel(C4)).dtype == jnp.float32
    C_field = jnp.broadcast_to(_materials()[1].elastic_stiffness_tensor()[..., None], (3, 3, 3, 3, 7))
    C6_field = tensor4_to_mandel(C_field)
    assert C6_field.shape == (6, 6, 7)
    np.testing.assert_allclose(mandel_to_tensor4(C6_field), C_field, rtol=1e-12, atol=1e-9)


def test_phase_stiffness_direction_and_scale():
    """Per-voxel rotation + scale == the dense rotated field (rotate_tensor4_field)."""
    from fftjax.materialmodels.tensors import rotate_tensor4_field, rotation_field_from_directions
    rng = np.random.default_rng(3)
    ti = _materials()[1]
    C_ref = ti.reference_stiffness_tensor()
    C_iso: jnp.ndarray = _materials()[0].elastic_stiffness_tensor()
    phase = jnp.asarray(rng.integers(0, 2, NV))
    d = jnp.where(phase == 1, jnp.asarray(rng.normal(size=(3, NV))), 0.0)
    s = jnp.asarray(rng.uniform(0.2, 1.0, NV))
    C = PhaseStiffness.from_tensors([C_iso, C_ref], phase, scale=s, direction=d)
    C_rot = rotate_tensor4_field(rotation_field_from_directions(d), C_ref)
    C_dense = jnp.where(phase == 1, C_rot, C_iso[..., None]) * s
    _, _, _, eps = _setup()
    tol = 1e-12 * float(jnp.max(jnp.abs(C_dense)))
    np.testing.assert_allclose(C.apply(eps), ddot42(C_dense, eps), atol=tol)
    np.testing.assert_allclose(C.dense(), C_dense, atol=tol)
    np.testing.assert_allclose(C.mean(), jnp.mean(C_dense, axis=-1), atol=tol)
    apply = jax.jit(lambda C, e: C.apply(e))
    np.testing.assert_allclose(apply(C, eps), ddot42(C_dense, eps), atol=tol)


def test_oriented_phase_must_be_transversely_isotropic():
    """A per-voxel direction fixes R only up to a spin about the fiber: an
    orthotropic phase must be rejected, a TransverseIsotropic one accepted."""
    import pytest
    from fftjax.materialmodels.assembly import assemble_C_field
    from fftjax.materialmodels.tensors import check_spin_invariant, voigt_to_tensor4

    ti = _materials()[1]
    check_spin_invariant(ti.reference_stiffness_tensor())        # no raise

    S = np.diag([1 / 15e3, 1 / 9e3, 1 / 230e3, 1 / 4e3, 1 / 24e3, 1 / 20e3])  # E1 != E2
    S[0, 1] = S[1, 0] = -0.3 / 15e3
    S[0, 2] = S[2, 0] = -0.02 / 15e3
    S[1, 2] = S[2, 1] = -0.03 / 9e3
    C_ortho = jnp.asarray(voigt_to_tensor4(np.linalg.inv(S)))

    class Orthotropic:
        fiber_dir = jnp.ones((3, NV))
        def reference_stiffness_tensor(self):
            return C_ortho

    with pytest.raises(ValueError, match="not transversely isotropic"):
        assemble_C_field([_materials()[0], cast(Any, Orthotropic())], jnp.zeros(NV, jnp.int32))
