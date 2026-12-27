"""Figures of the docs pages theory/coupled/cure and theory/coupled/permeation."""

import fftjax.utils.precision  # noqa: F401

from pathlib import Path

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from fftjax.materialmodels.cure.card import build_cure_materials, load_card
from fftjax.post.fields import crack_indicator
from fftjax.problems.cure import cure_cycle
from fftjax.utils.plotting import save_figure, use_style

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/static/img/theory"
OUT.mkdir(parents=True, exist_ok=True)
use_style()

# --- Cure: one material point of the RTM6 card along its cure cycle ------------------------
values, _, _ = load_card(ROOT / "configs/materials/rtm6_carbon.yaml")
matrix, _ = build_cure_materials(values)
cyc = values["cure_cycle"]
times, temps = cure_cycle(cyc["T_start"], cyc["segments"], dt=5.0, max_dT=2.0)

alpha, t_prev, T_prev = jnp.asarray(0.0), 0.0, float(cyc["T_start"])
hist = [(0.0, T_prev, 0.0, float(matrix.tg(0.0)), float(matrix.modulus(0.0, T_prev)))]
for t, T in zip(times, temps):
    alpha = matrix.kinetics.advance(alpha, T_prev, float(T), float(t - t_prev))
    hist.append((t, T, float(alpha), float(matrix.tg(alpha)), float(matrix.modulus(alpha, T))))
    t_prev, T_prev = float(t), float(T)
t_h, T, a, Tg, E = (np.array(c) for c in zip(*hist))
t_h = t_h / 3600.0
print(f"cure end state: alpha {a[-1]:.3f}  Tg {Tg[-1]:.1f} degC  E {E[-1]:.0f} MPa")
t_gel = float(np.interp(matrix.alpha_gel, a, t_h))
print(f"gel point alpha = {matrix.alpha_gel} reached after {t_gel:.2f} h")

fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.0), constrained_layout=True)
axes[0].plot(t_h, T, label=r"$\bar\vartheta$")
axes[0].plot(t_h, Tg, label=r"$T_g(\alpha)$")
axes[0].set_ylabel("temperature [°C]")
axes[0].legend()
axes[1].plot(t_h, a)
axes[1].axhline(matrix.alpha_gel, color="0.4", lw=0.8, ls="--")
axes[1].annotate("gel point", (t_h[-1], matrix.alpha_gel), ha="right", va="bottom", fontsize=8)
axes[1].set_ylabel(r"degree of cure $\alpha$ [-]")
axes[2].plot(t_h, E / 1e3)
axes[2].set_ylabel("matrix modulus [GPa]")
for ax in axes:
    ax.set_xlabel("time [h]")
save_figure(fig, OUT / "cure_cycle_rtm6.png", dpi=200)

# --- Permeation: permeability across a diffuse AT2 crack -----------------------------------
x = np.linspace(-4.0, 4.0, 16001)               # in units of l0
d = np.exp(-np.abs(x))
d_cr, contrast = 0.5, 1e4
h = np.asarray(crack_indicator(d, d_cr))
P = (1.0 - h) + h * contrast
print(f"band half-width l0 ln(1/d_cr) = {np.log(1 / d_cr):.4f} l0; numerically {np.abs(x[h > 0]).max():.4f} l0")

fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), constrained_layout=True)
axes[0].plot(x, d, label=r"damage $d$")
axes[0].plot(x, h, label=r"indicator $h(d)$")
axes[0].axhline(d_cr, color="0.4", lw=0.8, ls="--")
axes[0].set_xlabel(r"$x/\ell_0$ [-]")
axes[0].set_ylabel(r"$d$, $h$ [-]")
axes[0].legend(loc="upper right")
axes[1].semilogy(x, P)
axes[1].set_xlim(-2.0, 2.0)
axes[1].set_xlabel(r"$x/\ell_0$ [-]")
axes[1].set_ylabel(r"$P/P_{\mathrm{ph}}$ [-]")
save_figure(fig, OUT / "permeation_crack_profile.png", dpi=200)
