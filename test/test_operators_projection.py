"""
Gamma0Operator (operators/projection.py): parity with ifftn(G : fftn(x)) on
the full complex spectrum for both Green's-operator schemes, and self-adjointness.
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
from fftjax.operators.green import GreenOperatorBasic, GreenOperatorWillot, build_freq_grid, build_green_operator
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


def _full_spectrum_reference(m, scheme, v):
    """``ifftn(G : fftn(v))`` on the full complex spectrum of grid ``m``."""
    G = build_green_operator(build_freq_grid(m, L, full=True), 60.0, 30.0, scheme=scheme,
                             dx=tuple(Li / mi for Li, mi in zip(L, m)))
    vh = jnp.fft.fftn(v.reshape(3, 3, *m), axes=(-3, -2, -1)).reshape(3, 3, -1)
    return jnp.fft.ifftn(ddot42(G, vh).reshape(3, 3, *m), axes=(-3, -2, -1)).reshape(3, 3, -1)


# The standard scheme on an even grid is left out: its operator is not Hermitian
# on the Nyquist planes, where the complex transform averaged both signs of the
# Nyquist frequency and the half spectrum keeps one (test_standard_even_grid).
@pytest.mark.parametrize("scheme,m", [("rotated", (4, 4, 4)), ("rotated", (4, 6, 1)), ("standard", (5, 3, 5)),
                                      ("standard", (5, 7, 1))])
def test_matches_full_spectrum(scheme, m):
    v = jnp.asarray(np.random.default_rng(2).normal(size=(3, 3, int(np.prod(m)))))
    op = GreenOperatorBasic(m, L, 60.0, 30.0) if scheme == "standard" else \
        GreenOperatorWillot(m, L, 60.0, 30.0, tuple(Li / mi for Li, mi in zip(L, m)))
    expected = _full_spectrum_reference(m, scheme, v)
    assert jnp.abs(expected.imag).max() < 1e-12
    assert jnp.allclose(Gamma0Operator(m, op)(v), expected.real, atol=1e-12)


def test_standard_even_grid():
    """Differs from the full-spectrum result only on the Nyquist planes of x and y."""
    expected = _full_spectrum_reference(n, "standard", x)
    assert jnp.abs(expected.imag).max() > 1e-6            # the reference is not real there
    diff = jnp.fft.fftn((Gamma0Operator(n, GREEN_OPS["basic"])(x) - expected.real).reshape(3, 3, *n),
                        axes=(-3, -2, -1))
    off_nyquist = np.ones(n, bool)
    off_nyquist[n[0] // 2, :, :] = False
    off_nyquist[:, n[1] // 2, :] = False
    assert jnp.abs(diff[:, :, off_nyquist]).max() < 1e-12


@pytest.mark.parametrize("scheme", GREEN_OPS)
def test_self_adjoint(scheme):
    gamma0 = Gamma0Operator(n, GREEN_OPS[scheme])
    lhs, rhs = jnp.sum(gamma0(x) * y), jnp.sum(x * gamma0.T(y))
    assert abs(lhs - rhs) / abs(lhs) < 1e-10


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
