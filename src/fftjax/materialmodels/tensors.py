"""
Material tensor utilities: 4th-order Voigt (material cards) and Mandel
(StiffnessField) conversion, rotation and symmetry checks, and the rank-2
transversely isotropic transport tensor.

Voigt conversion is numpy (once per material); Mandel and rotation are
jax.numpy (per voxel). 2nd-order Voigt for output lives in post.fields.
"""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

_VOIGT_IJ = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
_SQ2 = 2.0 ** 0.5
_MANDEL_W = (1.0, 1.0, 1.0, _SQ2, _SQ2, _SQ2)
_MANDEL_I = np.array([i for i, _ in _VOIGT_IJ])
_MANDEL_J = np.array([j for _, j in _VOIGT_IJ])
_MANDEL_WW = np.outer(_MANDEL_W, _MANDEL_W)
_MANDEL_INDEX = np.zeros((3, 3), dtype=int)                  # (i, j) -> Voigt/Mandel index
for _I, (_i, _j) in enumerate(_VOIGT_IJ):
    _MANDEL_INDEX[_i, _j] = _MANDEL_INDEX[_j, _i] = _I


def voigt_to_tensor4(C_voigt: np.ndarray | jnp.ndarray) -> jnp.ndarray:
    """
    6x6 Voigt matrix (order 11, 22, 33, 12, 13, 23) -> (3, 3, 3, 3) tensor.

    Engineering shear (gamma = 2 eps, shear block G), as in datasheets and
    Abaqus: the only form in which the matrix is symmetric for anisotropic C.

    Returns
    -------
    C4 : (3, 3, 3, 3), major- and minor-symmetric
    """
    # A gather, so it also traces under jit (a material built inside a jitted local update).
    return jnp.asarray(C_voigt)[_MANDEL_INDEX[:, :, None, None], _MANDEL_INDEX[None, None, :, :]]


def tensor4_to_voigt(C4: np.ndarray) -> np.ndarray:
    """Inverse of ``voigt_to_tensor4`` (engineering shear)."""
    C4 = np.asarray(C4, dtype=float)
    return np.array([[C4[i, j, k, l] for (k, l) in _VOIGT_IJ] for (i, j) in _VOIGT_IJ])


def tensor2_to_mandel(t: jnp.ndarray) -> jnp.ndarray:
    """(3, 3, ...) -> (6, ...) of sym(t), shears times sqrt(2); same for stress and strain."""
    return jnp.stack([
        t[0, 0], t[1, 1], t[2, 2],
        _SQ2 * 0.5 * (t[0, 1] + t[1, 0]),
        _SQ2 * 0.5 * (t[0, 2] + t[2, 0]),
        _SQ2 * 0.5 * (t[1, 2] + t[2, 1]),
    ])


def mandel_to_tensor2(m: jnp.ndarray) -> jnp.ndarray:
    """Inverse of ``tensor2_to_mandel``: (6, ...) -> symmetric (3, 3, ...)."""
    s12, s13, s23 = m[3] / _SQ2, m[4] / _SQ2, m[5] / _SQ2
    return jnp.stack([
        jnp.stack([m[0], s12, s13]),
        jnp.stack([s12, m[1], s23]),
        jnp.stack([s13, s23, m[2]]),
    ])


def tensor4_to_mandel(C4: jnp.ndarray | np.ndarray) -> jnp.ndarray:
    """
    (3, 3, 3, 3, ...) -> (6, 6, ...) Mandel; symmetric if C4 is major-symmetric.

    Takes the minor-symmetric part first, so a tangent that splits d/deps_kl
    unevenly between kl and lk (possible with jacfwd) still maps sym(eps) correctly.
    """
    C4 = jnp.asarray(C4)
    C4 = 0.25 * (C4 + jnp.swapaxes(C4, 0, 1) + jnp.swapaxes(C4, 2, 3)
                 + jnp.swapaxes(jnp.swapaxes(C4, 0, 1), 2, 3))
    C6 = C4[_MANDEL_I[:, None], _MANDEL_J[:, None], _MANDEL_I[None, :], _MANDEL_J[None, :]]
    return C6 * jnp.asarray(_MANDEL_WW, C6.dtype).reshape((6, 6) + (1,) * (C6.ndim - 2))


def mandel_to_tensor4(C6: jnp.ndarray) -> jnp.ndarray:
    """Inverse of ``tensor4_to_mandel``: (6, 6, ...) -> minor-symmetric (3, 3, 3, 3, ...)."""
    C6 = C6 / jnp.asarray(_MANDEL_WW, C6.dtype).reshape((6, 6) + (1,) * (C6.ndim - 2))
    return C6[_MANDEL_INDEX[:, :, None, None], _MANDEL_INDEX[None, None, :, :]]


def stress_and_mandel_tangent(stress_fn, eps: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray, Any]:
    """
    One voxel's stress and consistent tangent, the tangent by ``jax.jacfwd`` in
    Mandel coordinates: 6 directions instead of 9, and the (6, 6) Mandel
    tangent directly (minor-symmetric by construction).

    Parameters
    ----------
    stress_fn : (3, 3) strain -> (sigma (3, 3), aux)
    eps       : (3, 3), evaluated as sym(eps)

    Returns
    -------
    sigma : (3, 3)
    C6    : (6, 6) Mandel tangent d sigma6 / d eps6
    aux   : stress_fn's aux at eps
    """
    def fn6(e6):
        sigma, aux = stress_fn(mandel_to_tensor2(e6))
        return tensor2_to_mandel(sigma), (sigma, aux)

    C6, (sigma, aux) = jax.jacfwd(fn6, has_aux=True)(tensor2_to_mandel(eps))
    return sigma, C6, aux


def rotation_from_direction(d: jnp.ndarray) -> jnp.ndarray:
    """
    Rotation R with ``R @ e_z = d``; columns are (e1', e2', d).

    A zero ``d`` gives the identity, not NaN: zero marks voxels outside the
    oriented phase, and one NaN there would poison the grid-wide average of
    the reference medium before phase masking removes it.
    """
    norm: jnp.ndarray = jnp.linalg.norm(d)
    degenerate = norm < 1e-12
    d = jnp.where(degenerate, jnp.array([0., 0., 1.]), d / jnp.where(degenerate, 1.0, norm))
    ref = jnp.where(jnp.abs(d[0]) < 0.9, jnp.array([1., 0., 0.]), jnp.array([0., 1., 0.]))
    e1 = ref - jnp.dot(ref, d) * d
    e1 = e1 / jnp.linalg.norm(e1)
    e2 = jnp.cross(d, e1)
    return jnp.stack([e1, e2, d], axis=1)


def rotate_tensor4(R: jnp.ndarray, C4: jnp.ndarray) -> jnp.ndarray:
    """``C_ijkl = R_ia R_jb R_kc R_ld C_abcd`` (local to global frame)."""
    return jnp.einsum('ia,jb,kc,ld,abcd->ijkl', R, R, R, R, C4)


def check_spin_invariant(C4: jnp.ndarray, what: str = "tensor", rtol: float = 1e-10) -> None:
    """
    Raise unless ``C4`` is unchanged by a rotation about z (transverse isotropy
    about z). A direction alone (rotation_from_direction) leaves that spin
    undefined, so only such tensors may be rotated per voxel by a direction.
    """
    t = 1.0                                           # generic angle, not a symmetry of any lattice
    Rz = jnp.array([[jnp.cos(t), -jnp.sin(t), 0.0], [jnp.sin(t), jnp.cos(t), 0.0], [0.0, 0.0, 1.0]])
    err = float(jnp.max(jnp.abs(rotate_tensor4(Rz, C4) - C4)))
    if err > rtol * float(jnp.max(jnp.abs(C4))):
        raise ValueError(
            f"{what} is not transversely isotropic about its local z axis (spin changes it "
            f"by {err:.3g}): a per-voxel fiber direction cannot orient it, the rotation "
            "about the fiber would be arbitrary")


def rotation_field_from_directions(d_field: jnp.ndarray) -> jnp.ndarray:
    """
    Per-voxel ``rotation_from_direction``: (3, Nv) -> (3, 3, Nv).

    Written with the voxel axis trailing instead of ``vmap``: vmap batches the
    leading axis and needs a final full-size transpose, an extra multi-GiB
    buffer that ran out of GPU memory at tens of millions of voxels.
    """
    norm: jnp.ndarray = jnp.linalg.norm(d_field, axis=0)
    degenerate = norm < 1e-12
    z_hat = jnp.array([0.0, 0.0, 1.0])[:, None]
    safe_norm = jnp.where(degenerate, 1.0, norm)
    d = jnp.where(degenerate[None, :], z_hat, d_field / safe_norm[None, :])

    x_hat = jnp.array([1.0, 0.0, 0.0])[:, None]
    y_hat = jnp.array([0.0, 1.0, 0.0])[:, None]
    ref = jnp.where(jnp.abs(d[0:1, :]) < 0.9, x_hat, y_hat)

    e1 = ref - jnp.sum(ref * d, axis=0, keepdims=True) * d
    e1 = e1 / jnp.linalg.norm(e1, axis=0, keepdims=True)
    e2 = jnp.cross(d, e1, axis=0)
    return jnp.stack([e1, e2, d], axis=1)


def rotate_tensor4_field(R_field: jnp.ndarray, C4: jnp.ndarray) -> jnp.ndarray:
    """One local ``C4`` rotated per voxel: (3, 3, Nv) x (3, 3, 3, 3) -> (3, 3, 3, 3, Nv)."""
    return jnp.einsum('iav,jbv,kcv,ldv,abcd->ijklv',
                       R_field, R_field, R_field, R_field, C4)


def transverse_isotropic_tensor2(a_L: float, a_T: float, fiber_dir: jnp.ndarray) -> jnp.ndarray:
    """
    ``a_T I + (a_L - a_T) d (x) d`` for the unit fiber direction d: (3,) ->
    (3, 3), or a per-voxel (3, Nv) -> (3, 3, Nv). A zero d is taken as Z
    (see rotation_from_direction).
    """
    d = jnp.asarray(fiber_dir, dtype=float)
    norm: jnp.ndarray = jnp.linalg.norm(d, axis=0, keepdims=True)
    degenerate = norm < 1e-12
    z_hat = jnp.array([0.0, 0.0, 1.0]).reshape((3,) + (1,) * (d.ndim - 1))
    d = jnp.where(degenerate, z_hat, d / jnp.where(degenerate, 1.0, norm))
    eye = jnp.eye(3).reshape((3, 3) + (1,) * (d.ndim - 1))
    return a_T * eye + (a_L - a_T) * jnp.einsum('i...,j...->ij...', d, d)


def isotropic_equivalent_lame(C4: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """
    Isotropic projection ``(lam0, mu0)`` of a stiffness tensor; exact for isotropic C4.

    K = C_iijj / 9 and mu0 = (C_ijij - 3K) / 10 are linear in C4, so this
    commutes with averaging over materials.
    """
    K = jnp.einsum('iijj->', C4) / 9.0
    mu0 = (jnp.einsum('ijij->', C4) - 3.0 * K) / 10.0
    lam0 = K - 2.0 * mu0 / 3.0
    return lam0, mu0


def is_major_symmetric(C4: np.ndarray | jnp.ndarray, atol: float = 1e-10) -> bool:
    """``C_ijkl == C_klij``."""
    C4 = np.asarray(C4)
    return bool(np.allclose(C4, np.transpose(C4, (2, 3, 0, 1)), atol=atol))


def is_minor_symmetric(C4: np.ndarray | jnp.ndarray, atol: float = 1e-10) -> bool:
    """``C_ijkl == C_jikl == C_ijlk``."""
    C4 = np.asarray(C4)
    return bool(
        np.allclose(C4, np.transpose(C4, (1, 0, 2, 3)), atol=atol)
        and np.allclose(C4, np.transpose(C4, (0, 1, 3, 2)), atol=atol)
    )
