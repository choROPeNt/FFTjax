"""
learning.surrogates.GPSurrogate, the GPJax wrapper used by
scripts/active_learning.py and the phi-sweep notebook.

1. 1-D fit (default Matern52) on a smooth function; predict() before fit() raises.
2. x_bounds sets the normalization (a stable space across refits on a growing set).
3. Two fits on identical data with the default key are identical.
4. 4-D Linear+Matern32: same mean, variance and hyperparameters as an inline
   copy of active_learning.py's original fit_and_predict.

GPClassifier (Laplace, probit):
5. The Newton iteration ends at the mode: g = K d log p / df there.
6. The predictive probability equals a brute-force integration over the latent
   posterior of a 2-point problem, to the accuracy of the Laplace approximation.
7. A separable 1-D set: class probabilities on the right side, 0.5 at the
   boundary; one class only, wrong labels and predict before fit raise.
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

from fftjax.learning.surrogates import GPClassifier, GPSurrogate, _laplace, _matern52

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


# ---- GPClassifier -----------------------------------------------------------------------

def test_classifier_mode_is_stationary():
    rng = np.random.default_rng(0)
    X = jnp.array(rng.uniform(size=(12, 2)))
    y = jnp.array(np.where(rng.uniform(size=12) < 0.5, -1.0, 1.0))
    theta = {"log_lengthscale": jnp.log(jnp.array([0.3, 0.7])), "log_variance": jnp.array(0.5),
             "mean": jnp.array(0.2)}
    _, a, _, _, K = _laplace(theta, X, y, 25)
    g = K @ a
    z = y * (theta["mean"] + g)
    d1 = y * jnp.exp(jax.scipy.stats.norm.logpdf(z) - jax.scipy.stats.norm.logcdf(z))
    assert float(jnp.max(jnp.abs(g - K @ d1))) < 1e-10


def test_classifier_matches_brute_force_posterior():
    """Two training points, fixed hyperparameters: integrate the exact latent posterior on a grid."""
    from scipy.stats import multivariate_normal, norm as snorm
    X = np.array([[0.2], [0.8]])
    y = np.array([0, 1])
    gp = GPClassifier(num_iters=0).fit(X, y, x_bounds=(np.zeros(1), np.ones(1)))
    ell, var, mean = gp.lengthscale, float(np.exp(gp.theta["log_variance"])), float(gp.theta["mean"])
    xs = np.array([[0.7]])
    Xall = jnp.array(np.vstack([X, xs]))
    K = np.array(_matern52(Xall, Xall, jnp.array(ell), var))
    f = np.linspace(-6, 6, 241)
    F1, F2 = np.meshgrid(f, f, indexing="ij")
    prior = multivariate_normal(np.full(2, mean), K[:2, :2]).pdf(np.stack([F1, F2], axis=-1))
    post = prior * snorm.cdf(-F1) * snorm.cdf(F2)
    post /= post.sum()
    # f* | f is Gaussian: average Phi(mean* / sqrt(1 + var*)) over the posterior of f
    w = np.linalg.solve(K[:2, :2], K[:2, 2])
    ms = mean + (F1 - mean) * w[0] + (F2 - mean) * w[1]
    vs = K[2, 2] - K[:2, 2] @ w
    exact = float(np.sum(post * snorm.cdf(ms / np.sqrt(1.0 + vs))))
    assert abs(float(gp.predict(xs)[0]) - exact) < 0.015
    assert exact > 0.55          # the test point is on the class-1 side


def test_classifier_separable_1d():
    X = np.linspace(0.0, 1.0, 16)
    y = (X > 0.5).astype(int)
    gp = GPClassifier().fit(X, y)
    p = gp.predict(np.array([0.05, 0.5, 0.95]))
    assert p[0] < 0.2 and p[2] > 0.8 and abs(p[1] - 0.5) < 0.1
    assert np.isfinite(np.array(gp.history)).all() and gp.history[-1] < gp.history[0]


def test_classifier_errors():
    with pytest.raises(RuntimeError):
        GPClassifier().predict(np.zeros((1, 1)))
    with pytest.raises(ValueError, match="one class"):
        GPClassifier().fit(np.linspace(0, 1, 4), np.ones(4))
    with pytest.raises(ValueError, match="0 / 1"):
        GPClassifier().fit(np.linspace(0, 1, 4), np.array([0, 1, 2, 1]))
