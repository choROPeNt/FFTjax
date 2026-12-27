"""Figures of the docs pages theory/data-driven: slab decomposition and one active-learning step."""

import fftjax.utils.precision  # noqa: F401

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from fftjax.learning.surrogates import GPSurrogate
from fftjax.utils.plotting import plasma_colors, save_figure, use_style

OUT = Path(__file__).resolve().parents[1] / "docs/static/img/theory"
OUT.mkdir(parents=True, exist_ok=True)
use_style()

# --- Figure 1: who owns which part of the grid during the distributed FFT ------------------
nd, n = 4, 8
owner_x = np.repeat(np.arange(nd), n // nd)[:, None] * np.ones((1, n))     # split along x
owner_y = owner_x.T                                                         # split along y
cmap = ListedColormap(plasma_colors(nd))
titles = ("slabs along $x$:\nFFT along $y$, $z$", "after the transpose:\nFFT along $x$",
          "transposed back:\nslabs along $x$")
fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9), constrained_layout=True)
for ax, own, title in zip(axes, (owner_x, owner_y, owner_x), titles):
    ax.imshow(own.T, origin="lower", cmap=cmap, extent=(0, n, 0, n))
    for k in range(n + 1):
        ax.axhline(k, color="white", lw=0.5)
        ax.axvline(k, color="white", lw=0.5)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
save_figure(fig, OUT / "datadriven_slabs.png", dpi=200)

# --- Figure 2: one active-learning step in one dimension ------------------------------------
def truth(x):
    return np.sin(3.0 * x) + 0.5 * x


x_pool = np.linspace(0.0, 3.0, 200)
x_train = np.array([0.05, 0.35, 0.7, 1.0, 1.3, 2.3, 2.6, 2.95])
gp = GPSurrogate(num_iters=2000, lr=0.05).fit(x_train, truth(x_train), x_bounds=(np.zeros(1), 3.0 * np.ones(1)),
                                             verbose=False)
mean, var = gp.predict(x_pool.reshape(-1, 1))
mean, std = np.asarray(mean).ravel(), np.sqrt(np.maximum(np.asarray(var).ravel(), 0.0))
k = int(np.argmax(std))
c = plasma_colors(3)

fig, ax = plt.subplots(figsize=(5.6, 3.3), constrained_layout=True)
ax.fill_between(x_pool, mean - 2 * std, mean + 2 * std, color=c[1], alpha=0.35, edgecolor=c[1],
                label=r"$\mu_{\mathrm{GP}} \pm 2 s_{\mathrm{GP}}$")
ax.plot(x_pool, truth(x_pool), color="0.5", ls="--", label="true map (unknown)")
ax.plot(x_pool, mean, color=c[0], label=r"GP mean $\mu_{\mathrm{GP}}$")
ax.plot(x_train, truth(x_train), ls="none", marker="o", color=c[0], label="simulated")
ax.axvline(x_pool[k], color=c[2], lw=1.2)
ax.plot([x_pool[k]], [mean[k]], ls="none", marker="D", color=c[2], label="next simulation")
ax.set_xlabel("descriptor [-]")
ax.set_ylabel("property [-]")
ax.legend(fontsize=7, ncol=2, loc="upper left")
ax.set_ylim(top=ax.get_ylim()[1] + 1.2)
save_figure(fig, OUT / "datadriven_active_learning.png", dpi=200)
print("next point at", x_pool[k], "std", std[k], "noise", gp.noise_std)

# --- Numbers quoted on the page differentiation: gradient of the mean stress w.r.t. E_matrix ---
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from fftjax.operators.green import GreenOperatorWillot, build_freq_grid  # noqa: E402
from fftjax.solvers.elliptic.vector.displacement_based import solve_displacement_based  # noqa: E402
from fftjax.solvers.elliptic.vector.lippmann_schwinger import solve_lippmann_schwinger  # noqa: E402

n3, L3 = (16, 16, 1), (1.0, 1.0, 1.0 / 16)
xc = (np.arange(16) + 0.5) / 16
Xc, Yc = np.meshgrid(xc, xc, indexing="ij")
phase = jnp.asarray(((Xc - 0.5) ** 2 + (Yc - 0.5) ** 2 < 0.09).astype(int).reshape(-1))
I2 = jnp.eye(3)
eps_bar = jnp.zeros((3, 3)).at[0, 0].set(0.01)
zero = jnp.zeros((3, 3))


def lame(E, nu):
    return E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))


def stiffness(E, nu):
    lam, mu = lame(E, nu)
    return (lam * jnp.einsum("ij,kl->ijkl", I2, I2)
            + mu * (jnp.einsum("ik,jl->ijkl", I2, I2) + jnp.einsum("il,jk->ijkl", I2, I2)))


def C_field(E):
    return jnp.where((phase == 0)[None, None, None, None, :], stiffness(E, 0.35)[..., None],
                     stiffness(70e3, 0.2)[..., None])


def displacement(control):
    xi = build_freq_grid(n3, L3)

    def f(E):
        out = solve_displacement_based(n3, C_field(E), xi, eps_bar, control, zero,
                                       toler_lin=1e-10, maxiter_lin=500, n_devices=1)
        return jnp.mean(out[1][0, 0])
    return f


def lippmann_schwinger(E):
    op = GreenOperatorWillot(n3, L3, *lame(30e3, 0.3), dx=tuple(a / b for a, b in zip(L3, n3)))
    out = solve_lippmann_schwinger(n3, C_field(E), op, eps_bar, toler_lin=1e-10, maxiter_lin=2000, n_devices=1)
    return jnp.mean(out[1][0, 0])


cases = {
    "displacement, strain control": displacement(((0, 0, 0),) * 3),
    "displacement, mixed control": displacement(((0, 0, 0), (0, 1, 0), (0, 0, 1))),
    "Lippmann-Schwinger": lippmann_schwinger,
}
E0 = 3500.0
for name, f in cases.items():
    fd = float((f(E0 + 1.0) - f(E0 - 1.0)) / 2.0)
    print(f"{name:30s} jacfwd {float(jax.jacfwd(f)(E0)):.8e}  grad {float(jax.grad(f)(E0)):.8e}  fd {fd:.8e}")
