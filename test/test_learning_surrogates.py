"""
learning.surrogates.GPSurrogate, the GPJax wrapper used by
scripts/active_learning.py and the phi-sweep notebook.

1. 1-D fit (default Matern52) on a smooth function; predict() before fit() raises.
2. x_bounds sets the normalization (a stable space across refits on a growing set).
3. Two fits on identical data with the default key are identical.
4. 4-D Linear+Matern32: same mean, variance and hyperparameters as an inline
   copy of active_learning.py's original fit_and_predict.
"""

import sys
sys.path.insert(0, "src")

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

import gpjax as gpx

from fftjax.learning.surrogates import GPSurrogate

X_train = np.linspace(0.0, 1.0, 10)
y_train = np.sin(2.0 * np.pi * X_train) + 0.5 * X_train
X_test = np.linspace(0.05, 0.95, 25)


def _unwrap(p):
    return p.unwrap() if hasattr(p, "unwrap") else jnp.asarray(p)


def _hyperparams(posterior):
    k_linear, k_matern = posterior.prior.kernel.kernels
    return {
        "linear_variance": float(_unwrap(k_linear.variance)),
        "matern_lengthscale": np.array(_unwrap(k_matern.lengthscale)),
        "matern_variance": float(_unwrap(k_matern.variance)),
        "noise_variance": float(_unwrap(posterior.likelihood.obs_stddev) ** 2),
        "mean_constant": float(_unwrap(posterior.prior.mean_function.constant)),
    }


def _reference_fit_and_predict(X_obs, y_obs, X_cand, n_iters=300, lr=0.01):
    """Inline copy of scripts/active_learning.py's original fit_and_predict."""
    def _normalize(X, lo, hi):
        return (X - lo) / np.where(hi > lo, hi - lo, 1.0)

    lo, hi = X_obs.min(0), X_obs.max(0)
    X = jnp.array(_normalize(X_obs, lo, hi))
    D = gpx.Dataset(X=X, y=jnp.array(y_obs))
    dims = list(range(X.shape[1]))
    # gpjax's stubs mark the kernels' defaulted fields as required
    kernel = gpx.kernels.SumKernel(kernels=[  # type: ignore[call-arg]
        gpx.kernels.Linear(active_dims=dims),
        gpx.kernels.Matern32(active_dims=dims),  # type: ignore[call-arg]
    ])
    meanf = gpx.mean_functions.Constant()
    try:
        prior = gpx.gps.Prior(mean_function=meanf, kernel=kernel)
    except AttributeError:
        prior = gpx.Prior(mean_function=meanf, kernel=kernel)  # type: ignore[attr-defined]
    try:
        likelihood = gpx.likelihoods.Gaussian()                      # gpjax >= 1  # pyright: ignore[reportCallIssue]
    except TypeError:
        likelihood = gpx.likelihoods.Gaussian(num_datapoints=D.n)   # gpjax < 1
    posterior = prior * likelihood
    opt_post, _ = gpx.fit(
        model=posterior,
        objective=lambda p, d: -gpx.objectives.conjugate_mll(p, d),  # type: ignore[arg-type]
        train_data=D, optim=optax.adam(lr), num_iters=n_iters,
        key=jax.random.PRNGKey(0), safe=True, verbose=False,
    )
    pred = opt_post.predict(jnp.array(_normalize(X_cand, lo, hi)), train_data=D)
    return np.array(pred.mean), np.array(pred.variance), _hyperparams(opt_post)


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        GPSurrogate(num_iters=300).predict(np.array([0.5]))


def test_1d_fit():
    mean, var = GPSurrogate(num_iters=300).fit(X_train, y_train, verbose=False).predict(X_test)
    y_true = np.sin(2.0 * np.pi * X_test) + 0.5 * X_test
    assert float(np.max(np.abs(mean - y_true))) < 0.15
    assert np.all(var >= 0.0)


def test_x_bounds_override():
    s_default = GPSurrogate(num_iters=50).fit(X_train, y_train, verbose=False)
    s_wide = GPSurrogate(num_iters=50).fit(X_train, y_train, x_bounds=(np.array([-1.0]), np.array([2.0])),
                                           verbose=False)
    assert s_default._X_lo is not None and s_default._X_hi is not None
    assert s_wide._X_lo is not None and s_wide._X_hi is not None
    assert np.allclose(s_default._X_lo, X_train.min()) and np.allclose(s_default._X_hi, X_train.max())
    assert np.allclose(s_wide._X_lo, -1.0) and np.allclose(s_wide._X_hi, 2.0)


def test_deterministic_refit():
    mean_a, var_a = GPSurrogate(num_iters=200).fit(X_train, y_train, verbose=False).predict(X_test)
    mean_b, var_b = GPSurrogate(num_iters=200).fit(X_train, y_train, verbose=False).predict(X_test)
    assert float(np.max(np.abs(mean_a - mean_b))) < 1e-8
    assert np.allclose(var_a, var_b, atol=1e-10)


def test_matches_original_fit_and_predict():
    rng = np.random.default_rng(0)
    rng.normal(size=10)                                 # keep the original draw sequence
    X_obs = rng.normal(size=(15, 4))
    y_obs = (X_obs[:, 0] - 0.5 * X_obs[:, 1] + 0.2 * X_obs[:, 2] ** 2).reshape(-1, 1)
    X_cand = rng.normal(size=(8, 4))

    dims = list(range(4))
    # gpjax's stubs mark the kernels' defaulted fields as required
    kernel = gpx.kernels.SumKernel(kernels=[  # type: ignore[call-arg]
        gpx.kernels.Linear(active_dims=dims),
        gpx.kernels.Matern32(active_dims=dims),  # type: ignore[call-arg]
    ])
    surrogate = GPSurrogate(kernel=kernel, num_iters=300, lr=0.01, standardize_y=False).fit(
        X_obs, y_obs, x_bounds=(X_obs.min(0), X_obs.max(0)), verbose=False)
    mean_new, var_new = surrogate.predict(X_cand)
    mean_ref, var_ref, hp_ref = _reference_fit_and_predict(X_obs, y_obs, X_cand)

    assert float(np.max(np.abs(mean_new - mean_ref.reshape(-1)))) < 1e-6
    assert float(np.max(np.abs(var_new - var_ref.reshape(-1)))) < 1e-6
    hp_new = _hyperparams(surrogate.posterior)
    for name in hp_ref:
        assert np.allclose(hp_ref[name], hp_new[name], atol=1e-6), name


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
