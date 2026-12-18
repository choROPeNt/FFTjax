"""
calibration.calibrate: calibrate_adam and calibrate_newton (from the inverse
calibration notebook).

Adam: converges on a quadratic with history[0] = (param_init, loss(param_init));
loss_tol stops early; a finite-difference gradient works the same; verbose does
not change the trajectory.
Newton: one step on an exact quadratic; on a quartic well fewer steps than
Adam and a monotonically shrinking error; loss_tol stops early.
"""

import sys
sys.path.insert(0, "src")

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)
import jax
import numpy as np
import pytest

from fftjax.calibration.calibrate import calibrate_adam, calibrate_newton

TARGET = 42.0
QUARTIC_TARGET = 5.0


def loss(p):
    return (p - TARGET) ** 2


def loss_quartic(p):
    """One clean minimum, non-constant curvature: Newton needs more than one step."""
    return (p - QUARTIC_TARGET) ** 4 + 0.5 * (p - QUARTIC_TARGET) ** 2


value_and_grad_autodiff = jax.jit(lambda p: (loss(p), jax.jacfwd(loss)(p)))


@pytest.fixture(scope="module")
def adam_run():
    return calibrate_adam(value_and_grad_autodiff, param_init=0.0, max_steps=200)


def test_adam_converges(adam_run):
    param, history = adam_run
    assert abs(param - TARGET) < 1e-2
    assert len(history) == 200
    p0, l0 = history[0]
    assert abs(p0) < 1e-12 and abs(l0 - float(loss(0.0))) < 1e-12, "history[0] is (param_init, loss(param_init))"


def test_adam_loss_tol_stops_early():
    param, history = calibrate_adam(value_and_grad_autodiff, param_init=0.0, max_steps=200, loss_tol=1.0)
    assert len(history) < 200
    assert history[-1][1] < 1.0
    assert abs(param - history[-1][0]) < 1e-9


def test_adam_finite_difference_gradient():
    h = 1e-3
    value_and_grad_fd = jax.jit(lambda p: (loss(p), (loss(p + h) - loss(p - h)) / (2.0 * h)))
    param, _ = calibrate_adam(value_and_grad_fd, param_init=0.0, max_steps=200)
    assert abs(param - TARGET) < 1e-2


def test_adam_verbose_same_trajectory(adam_run):
    param_v, history_v = calibrate_adam(value_and_grad_autodiff, param_init=0.0, max_steps=200,
                                        verbose=True, print_every=50)
    assert abs(param_v - adam_run[0]) < 1e-9
    assert history_v == adam_run[1]


def test_newton_one_step_on_quadratic():
    # loss_tol stops as soon as the first step's landing spot is recorded
    param, history = calibrate_newton(loss, param_init=0.0, max_steps=10, loss_tol=1e-6)
    assert len(history) == 2, "history[0] is the start, history[1] already the minimum"
    assert abs(param - TARGET) < 1e-8


def test_newton_quartic_fast_and_monotone():
    value_and_grad = jax.jit(lambda p: (loss_quartic(p), jax.jacfwd(loss_quartic)(p)))
    _, history_adam = calibrate_adam(value_and_grad, param_init=-5.0, max_steps=200, init_lr=5.0)
    param, history = calibrate_newton(loss_quartic, param_init=-5.0, max_steps=30)
    assert abs(param - QUARTIC_TARGET) < 1e-4
    assert len(history) < len(history_adam)
    errors = np.abs(np.array([p for p, _ in history]) - QUARTIC_TARGET)
    assert np.all(np.diff(errors) <= 1e-9), errors


def test_newton_loss_tol_stops_early():
    _, history = calibrate_newton(loss_quartic, param_init=-5.0, max_steps=30, loss_tol=1e-3)
    assert len(history) < 30
    assert history[-1][1] < 1e-3


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
