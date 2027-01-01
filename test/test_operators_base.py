"""
LinearOperator ABC (operators/base.py): composition, adjoint, and the default
``.T -> self`` on the Green's operators. Their closed form against the dense
tensors is checked in test_operators_green_galerkin.py.
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import sys
sys.path.insert(0, "src")

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)
import jax.numpy as jnp
import numpy as np
import pytest

from fftjax.operators.base import LinearOperator
from fftjax.operators.green import GreenOperatorBasic, GreenOperatorWillot


class _Scale(LinearOperator):
    """x -> a * x; adjoint is itself since a is real."""

    def __init__(self, a: float):
        self.a = a

    def __call__(self, x):
        return self.a * x

    @property
    def T(self):
        return self


class _Shift(LinearOperator):
    """Non-self-adjoint toy: right-multiply by a fixed matrix M along the last axis."""

    def __init__(self, M: jnp.ndarray):
        self.M = M

    def __call__(self, x):
        return x @ self.M

    @property
    def T(self):
        return _Shift(self.M.T)


class _NoAdjoint(LinearOperator):
    """Toy operator that forgets to override .T."""

    def __call__(self, x):
        return x


def test_composition_and_adjoint():
    """(A @ B)(x) == A(B(x)) and (A @ B).T == B.T @ A.T."""
    rng = np.random.default_rng(0)
    M = jnp.asarray(rng.normal(size=(4, 4)))
    x = jnp.asarray(rng.normal(size=(4,)))
    A, B = _Scale(2.0), _Shift(M)
    composed = A @ B
    assert jnp.allclose(composed(x), A(B(x)))
    assert jnp.allclose(composed.T(x), B.T(A.T(x)))


def test_missing_adjoint_raises():
    with pytest.raises(NotImplementedError):
        _NoAdjoint().T


@pytest.mark.parametrize("scheme", ["basic", "willot"])
def test_green_operator_self_adjoint(scheme):
    """<G x, y> == <x, G y>: the default .T -> self is valid (Γ_ijkl = Γ_klij)."""
    n, L = (4, 4, 4), (1.0, 1.0, 1.0)
    dx = tuple(Li / ni for Li, ni in zip(L, n))
    op = GreenOperatorBasic(n, L, 60.0, 30.0) if scheme == "basic" else GreenOperatorWillot(n, L, 60.0, 30.0, dx)
    rng = np.random.default_rng(0)
    Nh = op.n_hat.shape[-1]   # Fourier-space operator: half-spectrum bins
    x = jnp.asarray(rng.normal(size=(3, 3, Nh)))
    y = jnp.asarray(rng.normal(size=(3, 3, Nh)))
    lhs, rhs = jnp.sum(op(x) * y), jnp.sum(x * op.T(y))
    assert abs(lhs - rhs) / abs(lhs) < 1e-10


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
