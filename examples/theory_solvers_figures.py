"""Figure of the docs page theory/foundations/iterative-solvers: CG iterations against stiffness contrast."""

import fftjax.utils.precision  # noqa: F401

from pathlib import Path

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from fftjax.materialmodels.elastic.isotropic import LinearElasticIsotropic
from fftjax.problems.elastic import solve_elastic
from fftjax.utils.plotting import save_figure, use_style

OUT = Path(__file__).resolve().parents[1] / "docs/static/img/theory"
OUT.mkdir(parents=True, exist_ok=True)
use_style()

n, L = (64, 64, 1), (1.0, 1.0, 1.0 / 64)
x = (np.arange(64) + 0.5) / 64
X, Y = np.meshgrid(x, x, indexing="ij")
phase = jnp.asarray(((X - 0.5) ** 2 + (Y - 0.5) ** 2 < 0.31**2).astype(np.int32).ravel())
eps_bar = jnp.zeros((3, 3)).at[0, 0].set(1e-3)

contrasts = np.array([2, 5, 10, 30, 100, 300, 1000, 3000, 10000])
iters = {}
for formulation, scheme, label in (
    ("lippmann_schwinger", "standard", "Lippmann-Schwinger, standard"),
    ("lippmann_schwinger", "rotated", "Lippmann-Schwinger, rotated"),
    ("displacement", "rotated", "displacement-based, preconditioned"),
):
    its = []
    for c in contrasts:
        materials = [LinearElasticIsotropic(1.0, 0.3), LinearElasticIsotropic(float(c), 0.3)]
        sol = solve_elastic(n, L, phase, materials, eps_bar, formulation=formulation, scheme=scheme,
                            toler_lin=1e-8, maxiter_lin=5000, n_devices=1)[-1].solution
        its.append(int(sol.solution.status.iterations))
        print(label, c, its[-1], bool(sol.converged))
    iters[label] = its

fig, ax = plt.subplots(figsize=(4.6, 3.3), constrained_layout=True)
for label, its in iters.items():
    ax.loglog(contrasts, its, marker="o", ms=3, label=label)
ax.loglog(contrasts, 4 * np.sqrt(contrasts), color="0.5", ls="--", lw=0.8, label=r"$\propto \sqrt{\mathrm{contrast}}$")
ax.set_xlabel("stiffness contrast [-]")
ax.set_ylabel("CG iterations [-]")
ax.legend()
save_figure(fig, OUT / "solvers_cg_contrast.png", dpi=200)
