"""
Gamma0 operator for the Lippmann-Schwinger scheme: the Green tensor applied in
Fourier space to a real-space field.

G0 is already folded into the Green operator (via n_hat = xi/|xi|), so there is
no separate gradient operator to compose.
"""

from __future__ import annotations

import jax.numpy as jnp

from fftjax.operators.base import LinearOperator
from fftjax.operators.fft import irfftn_flat, rfftn_flat


class Gamma0Operator(LinearOperator):
    """
    ``x -> irfftn(green_op(rfftn(x)))`` on a (3, 3, Nv) field over grid ``n``,
    one device. Self-adjoint. The domain-decomposed solvers apply the Green
    operator per slab under ``shard_map`` instead.
    """

    def __init__(self, n: tuple[int, ...], green_op: LinearOperator):
        self.n = n
        self.green_op = green_op

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        """x, result: (3, 3, Nv) real-space field."""
        return irfftn_flat(self.green_op(rfftn_flat(x, self.n)), self.n)

    @property
    def T(self) -> LinearOperator:
        return self
