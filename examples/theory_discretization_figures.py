"""Figures of the docs page theory/foundations/discretization: voxel grid and discrete frequencies."""

import fftjax.utils.precision  # noqa: F401

from pathlib import Path

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from fftjax.operators.green import build_freq_grid, build_willot_freq, nyquist_safe_xi
from fftjax.utils.plotting import save_figure, use_style

OUT = Path(__file__).resolve().parents[1] / "docs/static/img/theory"
OUT.mkdir(parents=True, exist_ok=True)
use_style()


def fiber_image(n: int, radius: float = 0.31) -> np.ndarray:
    """Periodic unit cell with one centered fiber, sampled at the n x n voxel centers."""
    x = (np.arange(n) + 0.5) / n
    X, Y = np.meshgrid(x, x, indexing="ij")
    return ((X - 0.5) ** 2 + (Y - 0.5) ** 2 < radius**2).astype(float)


# --- Figure 1: from geometry to voxels ---------------------------------------------------
n = 12
fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.5), constrained_layout=True)
axes[0].imshow(fiber_image(480).T, origin="lower", extent=(0, 1, 0, 1), vmin=-0.35, vmax=1.6)
axes[0].set_title("microstructure")
axes[1].imshow(fiber_image(n).T, origin="lower", extent=(0, 1, 0, 1), vmin=-0.35, vmax=1.6)
for k in range(n + 1):
    axes[1].axhline(k / n, color="white", lw=0.6)
    axes[1].axvline(k / n, color="white", lw=0.6)
c = (np.arange(n) + 0.5) / n
axes[1].plot(*np.meshgrid(c, c), ls="none", marker=".", ms=2.5, color="white")
axes[1].set_title(rf"voxel grid, $n = {n} \times {n}$")
for ax in axes:
    ax.axis("off")
save_figure(fig, OUT / "discretization_grid.png", dpi=200)

# --- Figure 2: what the grid does to the derivative ---------------------------------------
q = np.linspace(0.0, np.pi, 200)
n2 = (16, 16, 1)
L = (1.0, 1.0, 1.0 / 16)
h = tuple(Li / ni for Li, ni in zip(L, n2))
xi_eff = np.asarray(build_willot_freq(build_freq_grid(n2, L, full=True), h))
mag = np.fft.fftshift((np.sqrt((xi_eff**2).sum(0)) * h[0]).reshape(n2[:2]))

fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), constrained_layout=True)
axes[0].plot(q, q, label=r"standard, $\xi$")
axes[0].plot(q, 2 * np.sin(q / 2), label="rotated, along an axis")
axes[0].plot(np.sqrt(2) * q, np.sqrt(2) * q, color="#0d0887")
axes[0].plot(np.sqrt(2) * q, np.sqrt(2) * np.sin(q), label="rotated, along the diagonal")
axes[0].set_ylim(top=6.2)
axes[0].set_xlabel(r"$|\xi|\,h$ [-]")
axes[0].set_ylabel(r"$|\xi^{\mathrm{eff}}|\,h$ [-]")
axes[0].legend(loc="upper left")
k = np.arange(-8, 8)
im = axes[1].pcolormesh(k, k, mag.T, shading="nearest")
axes[1].set_aspect("equal")
axes[1].set_xticks(np.arange(-8, 8, 2))
axes[1].set_yticks(np.arange(-8, 8, 2))
axes[1].set_xlabel(r"$k_x$ [-]")
axes[1].set_ylabel(r"$k_y$ [-]")
fig.colorbar(im, ax=axes[1], label=r"$|\xi^{\mathrm{eff}}|\,h$ [-]")
save_figure(fig, OUT / "discretization_frequencies.png", dpi=200)

# --- Numbers quoted on the page ------------------------------------------------------------
# Spectral derivative of a real field on an even grid: imaginary garbage unless Nyquist is zeroed.
n1, L1 = (8,), (1.0,)
f = jnp.asarray(np.random.default_rng(0).standard_normal(8))
xi = build_freq_grid(n1, L1, full=True)
for name, x in (("raw xi", xi), ("nyquist_safe_xi", nyquist_safe_xi(xi, n1))):
    df = jnp.fft.ifft(1j * x[0] * jnp.fft.fft(f))
    print(f"{name:16s} max |Im df/dx| = {float(jnp.abs(df.imag).max()):.3e}")
print("rotated: |xi_eff| h at (kx, ky) = (-8, -8):", mag[0, 0], " at (-8, 0):", mag[0, 8])
