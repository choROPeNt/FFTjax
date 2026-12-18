"""
Gamma0 operator for the Lippmann-Schwinger scheme: the Green tensor applied in
Fourier space to a real-space field.

G0 is already folded into the Green operator (via n_hat = xi/|xi|), so there is
no separate gradient operator to compose.
"""

from __future__ import annotations

import jax.numpy as jnp

from fftjax.operators.base import LinearOperator


class Gamma0Operator(LinearOperator):
    """
    ``x -> ifftn(green_op(fftn(x)))`` on a (3, 3, Nv) field over grid ``n``,
    one device. Self-adjoint. The domain-decomposed solvers apply the Green
    operator per slab under ``shard_map`` instead.
    """

    def __init__(self, n: tuple[int, ...], green_op: LinearOperator):
        self.n = n
        self.green_op = green_op

    def _fft(self, x: jnp.ndarray) -> jnp.ndarray:
        s = x.shape
        return jnp.fft.fftn(x.reshape(s[:-1] + self.n), axes=(-3, -2, -1)).reshape(s)

    def _ifft(self, x: jnp.ndarray) -> jnp.ndarray:
        s = x.shape
        return jnp.fft.ifftn(x.reshape(s[:-1] + self.n), axes=(-3, -2, -1)).real.reshape(s)

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        """x, result: (3, 3, Nv) real-space field."""
        return self._ifft(self.green_op(self._fft(x)))

    @property
    def T(self) -> LinearOperator:
        return self
