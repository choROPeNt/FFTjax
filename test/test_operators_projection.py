"""
Gamma0Operator (operators/projection.py): parity with ifftn(G : fftn(x)) on
both Green's-operator schemes, and self-adjointness.
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import sys
sys.path.insert(0, "src")

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)
import jax.numpy as jnp
import numpy as np
import pytest

from fftjax.operators.general_functions import ddot42
from fftjax.operators.green import GreenOperatorBasic, GreenOperatorWillot
from fftjax.operators.projection import Gamma0Operator

n = (4, 4, 4)
L = (1.0, 1.0, 1.0)
dx = tuple(Li / ni for Li, ni in zip(L, n))
Nv = int(np.prod(n))
_rng = np.random.default_rng(1)
x = jnp.asarray(_rng.normal(size=(3, 3, Nv)))
y = jnp.asarray(_rng.normal(size=(3, 3, Nv)))

GREEN_OPS = {
    "basic": GreenOperatorBasic(n, L, 60.0, 30.0),
    "willot": GreenOperatorWillot(n, L, 60.0, 30.0, dx),
}


def _fft(v):
    s = v.shape
    return jnp.fft.fftn(v.reshape(s[:-1] + n), axes=(-3, -2, -1)).reshape(s)


def _ifft(v):
    s = v.shape
    return jnp.fft.ifftn(v.reshape(s[:-1] + n), axes=(-3, -2, -1)).real.reshape(s)


@pytest.mark.parametrize("scheme", GREEN_OPS)
def test_matches_manual_fft_contraction(scheme):
    green_op = GREEN_OPS[scheme]
    expected = _ifft(ddot42(green_op.dense(), _fft(x)))
    assert jnp.allclose(Gamma0Operator(n, green_op)(x), expected)


@pytest.mark.parametrize("scheme", GREEN_OPS)
def test_self_adjoint(scheme):
    gamma0 = Gamma0Operator(n, GREEN_OPS[scheme])
    lhs, rhs = jnp.sum(gamma0(x) * y), jnp.sum(x * gamma0.T(y))
    assert abs(lhs - rhs) / abs(lhs) < 1e-10


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
