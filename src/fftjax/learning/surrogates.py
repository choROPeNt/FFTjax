"""Gaussian-process surrogates for structure-property sweeps and active learning:
GPSurrogate (regression, GPJax) and GPClassifier (binary class, Laplace approximation)."""

import jax
import jax.numpy as jnp
import numpy as np
import optax

import gpjax as gpx
from jax.scipy.linalg import cho_solve, solve_triangular
from jax.scipy.stats import norm


def _minmax(x: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    span = np.where(hi > lo, hi - lo, 1.0)
    return (x - lo) / span


class GPSurrogate:
    """
    Exact GP regression on X (n, d), y (n,). X is min-max normalized and y
    standardized for conditioning; predict() returns original units.

    Parameters
    ----------
    kernel        : gpjax kernel (default Matern52)
    mean_function : gpjax mean function (default Constant)
    num_iters, lr : Adam steps and learning rate
    key           : PRNG key (default PRNGKey(0), so refits are deterministic)
    standardize_y : standardize y (False reproduces raw-y fits)
    """

    def __init__(self, kernel=None, mean_function=None, num_iters: int = 500,
                 lr: float = 0.01, key=None, standardize_y: bool = True):
        # gpjax's stubs mark the kernel's defaulted fields as required
        self.kernel = kernel if kernel is not None else gpx.kernels.Matern52()  # type: ignore[call-arg]
        self.mean_function = mean_function if mean_function is not None else gpx.mean_functions.Constant()
        self.num_iters = num_iters
        self.lr = lr
        self.key = key if key is not None else jax.random.PRNGKey(0)
        self.standardize_y = standardize_y

        self.posterior = None
        self.train_data = None
        self.history = None
        self._X_lo = None
        self._X_hi = None
        self._y_mean = None
        self._y_std = None

    def fit(self, X, y, x_bounds: tuple | None = None, verbose: bool = True) -> "GPSurrogate":
        """
        Fit on (X, y); a 1-D X is n samples of one feature.

        ``x_bounds = (lo, hi)`` fixes the normalization (pass the full
        candidate pool's bounds in a growing active-learning loop so it stays
        stable). ``verbose=False`` silences gpx.fit. Returns self.
        """
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        y = np.asarray(y, dtype=float).reshape(-1, 1)

        if x_bounds is not None:
            self._X_lo = np.asarray(x_bounds[0], dtype=float)
            self._X_hi = np.asarray(x_bounds[1], dtype=float)
        else:
            self._X_lo = X.min(axis=0)
            self._X_hi = X.max(axis=0)
        if self.standardize_y:
            self._y_mean = float(y.mean())
            self._y_std = float(y.std() + 1e-12)
        else:
            self._y_mean = 0.0
            self._y_std = 1.0

        Xn = jnp.array(_minmax(X, self._X_lo, self._X_hi))
        yn = jnp.array((y - self._y_mean) / self._y_std)
        D = gpx.Dataset(X=Xn, y=yn)

        try:
            prior = gpx.gps.Prior(mean_function=self.mean_function, kernel=self.kernel)
        except AttributeError:
            prior = gpx.Prior(mean_function=self.mean_function, kernel=self.kernel)  # type: ignore[attr-defined]
        try:
            likelihood = gpx.likelihoods.Gaussian()                      # gpjax >= 1  # pyright: ignore[reportCallIssue]
        except TypeError:
            likelihood = gpx.likelihoods.Gaussian(num_datapoints=D.n)   # gpjax < 1
        posterior = prior * likelihood

        self.posterior, self.history = gpx.fit(
            model=posterior,
            objective=lambda p, d: -gpx.objectives.conjugate_mll(p, d),  # type: ignore[arg-type]
            train_data=D,
            optim=optax.adam(self.lr),
            num_iters=self.num_iters,
            key=self.key,
            safe=True,
            verbose=verbose,
        )
        self.train_data = D
        return self

    def predict(self, X_new, noise: bool = False):
        """
        Posterior mean and variance at X_new (m, d), in original units; a 1-D
        X_new is m points for d = 1, else one point. ``noise=True`` adds the
        fitted observation noise: the variance of a new observation, not of the
        latent function (the latter is what an acquisition wants).
        """
        if self.posterior is None:
            raise RuntimeError("GPSurrogate.predict() called before fit()")
        assert self._X_lo is not None and self._X_hi is not None   # set by fit()
        assert self._y_mean is not None and self._y_std is not None

        X_new = np.asarray(X_new, dtype=float)
        d = self._X_lo.shape[0]
        if X_new.ndim == 1:
            X_new = X_new.reshape(-1, 1) if d == 1 else X_new.reshape(1, -1)

        Xn = jnp.array(_minmax(X_new, self._X_lo, self._X_hi))
        pred = self.posterior.predict(Xn, train_data=self.train_data)  # type: ignore[union-attr]

        mean = np.array(pred.mean).reshape(-1) * self._y_std + self._y_mean
        variance = np.array(pred.variance).reshape(-1) * (self._y_std ** 2)
        if noise:
            variance = variance + self.noise_std ** 2
        return mean, variance

    @property
    def noise_std(self) -> float:
        """Fitted observation noise (standard deviation), in original units of y."""
        if self.posterior is None:
            raise RuntimeError("GPSurrogate.noise_std read before fit()")
        assert self._y_std is not None
        sd = self.posterior.likelihood.obs_stddev  # type: ignore[union-attr]
        try:
            import paramax                           # gpjax >= 1 wraps its parameters
            sd = paramax.unwrap(sd)
        except ImportError:
            sd = getattr(sd, "value", sd)
        return float(np.asarray(sd)) * self._y_std


def _matern52(Xa: jnp.ndarray, Xb: jnp.ndarray, lengthscale: jnp.ndarray, variance) -> jnp.ndarray:
    d2 = jnp.sum(((Xa[:, None, :] - Xb[None, :, :]) / lengthscale) ** 2, axis=-1)
    r = jnp.sqrt(d2 + 1e-12) * jnp.sqrt(5.0)
    return variance * (1.0 + r + r ** 2 / 3.0) * jnp.exp(-r)


def _laplace(theta: dict, X: jnp.ndarray, y: jnp.ndarray, newton_iters: int):
    """Mode of the latent posterior and what prediction needs (Rasmussen & Williams 2006,
    Algorithm 3.1), probit likelihood, y in {-1, +1}. Returns (log marginal likelihood
    estimate, a = K^-1 g, sqrt(W), L = chol(I + W^1/2 K W^1/2), K)."""
    n = X.shape[0]
    K = _matern52(X, X, jnp.exp(theta["log_lengthscale"]), jnp.exp(theta["log_variance"]))
    K = K + 1e-8 * jnp.eye(n)
    m = theta["mean"]

    def derivs(g):
        z = y * (m + g)
        ratio = jnp.exp(norm.logpdf(z) - norm.logcdf(z))        # phi(z) / Phi(z)
        return y * ratio, ratio * (ratio + z)                    # d log p / df, W = -d2 log p / df2

    def step(g, _):
        d1, W = derivs(g)
        sW = jnp.sqrt(W)
        L = jnp.linalg.cholesky(jnp.eye(n) + sW[:, None] * K * sW[None, :])
        b = W * g + d1
        a = b - sW * cho_solve((L, True), sW * (K @ b))
        return K @ a, None

    g, _ = jax.lax.scan(step, jnp.zeros(n), None, length=newton_iters)
    d1, W = derivs(g)
    sW = jnp.sqrt(W)
    L = jnp.linalg.cholesky(jnp.eye(n) + sW[:, None] * K * sW[None, :])
    a = d1                                                       # at the mode g = K d1
    lml = -0.5 * a @ g + jnp.sum(norm.logcdf(y * (m + g))) - jnp.sum(jnp.log(jnp.diagonal(L)))
    return lml, a, sW, L, K


class GPClassifier:
    """
    Binary GP classification: latent f ~ GP(mean, Matern-5/2 with one length per
    input), p(class 1 | f) = Phi(f) (probit), Laplace approximation of the latent
    posterior. X is min-max normalized as in GPSurrogate.

    The hyperparameters (lengths, variance, constant mean) maximize the Laplace
    estimate of the log marginal likelihood plus weak log-normal priors: with the
    few labels of an active-learning start the likelihood alone runs to a zero
    length or an infinite variance.

    Parameters
    ----------
    num_iters, lr    : Adam steps and learning rate
    newton_iters     : Newton steps for the mode of the latent posterior
    lengthscale_prior: (median, sigma of the log) of a length in the normalized inputs
    variance_prior   : the same for the latent variance
    """

    def __init__(self, num_iters: int = 300, lr: float = 0.05, newton_iters: int = 25,
                 lengthscale_prior: tuple[float, float] = (0.5, 1.0),
                 variance_prior: tuple[float, float] = (1.0, 1.0)):
        self.num_iters = num_iters
        self.lr = lr
        self.newton_iters = newton_iters
        self.lengthscale_prior = lengthscale_prior
        self.variance_prior = variance_prior
        self.theta = None
        self.history = None
        self._state = None
        self._X_lo = None
        self._X_hi = None

    def fit(self, X, y, x_bounds: tuple | None = None) -> "GPClassifier":
        """Fit on X (n, d) and labels y (n,) in {0, 1} (or bool); both classes must occur.
        ``x_bounds`` as in GPSurrogate.fit. Returns self."""
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        y = np.asarray(y).astype(float).reshape(-1)
        if not np.all((y == 0.0) | (y == 1.0)):
            raise ValueError("GPClassifier.fit: labels must be 0 / 1")
        if y.min() == y.max():
            raise ValueError("GPClassifier.fit: only one class in the labels")
        if x_bounds is not None:
            self._X_lo = np.asarray(x_bounds[0], dtype=float)
            self._X_hi = np.asarray(x_bounds[1], dtype=float)
        else:
            self._X_lo, self._X_hi = X.min(axis=0), X.max(axis=0)
        Xn = jnp.array(_minmax(X, self._X_lo, self._X_hi))
        ys = jnp.array(2.0 * y - 1.0)
        d = Xn.shape[1]
        (l_med, l_sig), (v_med, v_sig) = self.lengthscale_prior, self.variance_prior
        newton_iters = self.newton_iters

        def loss(theta):
            lml = _laplace(theta, Xn, ys, newton_iters)[0]
            prior = (-0.5 * jnp.sum(((theta["log_lengthscale"] - np.log(l_med)) / l_sig) ** 2)
                     - 0.5 * ((theta["log_variance"] - np.log(v_med)) / v_sig) ** 2
                     - 0.5 * theta["mean"] ** 2)
            return -(lml + prior)

        theta = {"log_lengthscale": jnp.full(d, np.log(l_med)), "log_variance": jnp.array(np.log(v_med)),
                 "mean": jnp.array(0.0)}
        opt = optax.adam(self.lr)

        @jax.jit
        def run(theta):
            def body(carry, _):
                theta, state = carry
                value, grad = jax.value_and_grad(loss)(theta)
                updates, state = opt.update(grad, state)
                return (optax.apply_updates(theta, updates), state), value
            (theta, _), values = jax.lax.scan(body, (theta, opt.init(theta)), None, length=self.num_iters)
            return theta, values

        self.theta, self.history = run(theta)
        _, a, sW, L, _ = _laplace(self.theta, Xn, ys, newton_iters)
        self._state = (Xn, a, sW, L)
        return self

    def predict_latent(self, X_new):
        """Mean and variance of the latent f at X_new (m, d) (Algorithm 3.2)."""
        if self._state is None or self.theta is None:
            raise RuntimeError("GPClassifier.predict() called before fit()")
        assert self._X_lo is not None and self._X_hi is not None
        X_new = np.asarray(X_new, dtype=float)
        d = self._X_lo.shape[0]
        if X_new.ndim == 1:
            X_new = X_new.reshape(-1, 1) if d == 1 else X_new.reshape(1, -1)
        Xn, a, sW, L = self._state
        ell, var = jnp.exp(self.theta["log_lengthscale"]), jnp.exp(self.theta["log_variance"])
        Ks = _matern52(jnp.array(_minmax(X_new, self._X_lo, self._X_hi)), Xn, ell, var)   # (m, n)
        mean = self.theta["mean"] + Ks @ a
        v = solve_triangular(L, (sW[None, :] * Ks).T, lower=True)                          # (n, m)
        variance = jnp.maximum(var - jnp.sum(v ** 2, axis=0), 0.0)
        return np.array(mean), np.array(variance)

    def predict(self, X_new) -> np.ndarray:
        """Probability of class 1 at X_new (m, d), the probit averaged over the latent."""
        mean, variance = self.predict_latent(X_new)
        return np.array(norm.cdf(mean / np.sqrt(1.0 + variance)))

    @property
    def lengthscale(self) -> np.ndarray:
        """Fitted lengths, one per input, in the normalized (0 to 1) inputs."""
        if self.theta is None:
            raise RuntimeError("GPClassifier.lengthscale read before fit()")
        return np.exp(np.array(self.theta["log_lengthscale"]))
