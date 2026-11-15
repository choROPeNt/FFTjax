"""
Mandel (6-component) form of symmetric second-order tensor fields and of
fourth-order tensors with the minor symmetries, in ``jax.numpy`` -- what the
lean matvec of problems.mechanics.build_newton_kernels works on.

Component order ``[11, 22, 33, 12, 13, 23]`` (materialmodels.tensors._VOIGT_IJ,
post.fields._VOIGT_IJ), shear components scaled by sqrt(2). With that scaling

    a : b            = a6 . b6
    (C : eps)6       = C66 @ eps6

hold for ANY fourth-order tensor with the two minor symmetries
(C_ijkl = C_jikl = C_ijlk). The major symmetry C_ijkl = C_klij is NOT needed and
not imposed: the tangent of a non-associated Drucker-Prager model has none, and
its 6x6 form is correspondingly non-symmetric.

The layout of every array is the solvers': tensor indices first, anything else
(the voxel axis, or a Fourier grid) trailing.
"""

import utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

import jax.numpy as jnp

MANDEL_IJ = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
SQRT2 = 2.0 ** 0.5
MANDEL_W = (1.0, 1.0, 1.0, SQRT2, SQRT2, SQRT2)
# MANDEL_OF[i][j]: position of the (i, j) component in the 6-vector
MANDEL_OF = ((0, 3, 4), (3, 1, 5), (4, 5, 2))


def sym_to_mandel(a: jnp.ndarray) -> jnp.ndarray:
    """(3, 3, ...) symmetric -> (6, ...). Reads the upper triangle only."""
    return jnp.stack([a[i, j] * w for (i, j), w in zip(MANDEL_IJ, MANDEL_W)])


def mandel_to_sym(v: jnp.ndarray) -> jnp.ndarray:
    """(6, ...) -> (3, 3, ...) symmetric; inverse of sym_to_mandel."""
    return jnp.stack([jnp.stack([v[MANDEL_OF[i][j]] / MANDEL_W[MANDEL_OF[i][j]]
                                 for j in range(3)]) for i in range(3)])


def tangent_to_mandel(C4: jnp.ndarray) -> jnp.ndarray:
    """
    (3, 3, 3, 3, ...) -> (6, 6, ...), ``C66[a, b] = w_a w_b C4[i, j, k, l]``.

    Exact for a tensor with both minor symmetries. One without them is first
    averaged over (i, j) <-> (j, i) and (k, l) <-> (l, k): acting on a symmetric
    strain that changes nothing on the (k, l) side, and on the (i, j) side it
    returns the symmetric part of the stress. The major symmetry is left alone.
    """
    rows = []
    for a, (i, j) in enumerate(MANDEL_IJ):
        row = []
        for b, (k, l) in enumerate(MANDEL_IJ):
            left = ((i, j),) if i == j else ((i, j), (j, i))
            right = ((k, l),) if k == l else ((k, l), (l, k))
            terms = [C4[p, q, r, s] for p, q in left for r, s in right]
            c = terms[0]
            for t in terms[1:]:
                c = c + t
            row.append(c * (MANDEL_W[a] * MANDEL_W[b] / len(terms)))
        rows.append(jnp.stack(row))
    return jnp.stack(rows)


def mandel_to_tangent(C66: jnp.ndarray) -> jnp.ndarray:
    """(6, 6, ...) -> (3, 3, 3, 3, ...) with both minor symmetries; inverse of
    tangent_to_mandel on such tensors."""
    def entry(i, j, k, l):
        a, b = MANDEL_OF[i][j], MANDEL_OF[k][l]
        return C66[a, b] / (MANDEL_W[a] * MANDEL_W[b])
    return jnp.stack([jnp.stack([jnp.stack([jnp.stack([entry(i, j, k, l)
                                                       for l in range(3)])
                                            for k in range(3)])
                                 for j in range(3)])
                      for i in range(3)])
