"""
Spread of the homogenized elastic properties of an SVE ensemble
(scripts/simulation/solve_elastic_ensemble.py), per sample.

    python scripts/postprocessing/plot_elastic_ensemble.py output/simulation/elastic_ensemble_cf_pa6
    python scripts/postprocessing/plot_elastic_ensemble.py <folder> --experiment data/experiments/cf_pa6_static.csv

Writes to the folder:
    elastic_ensemble_density.png   kernel density per sample of phi and every property
    elastic_ensemble_phi.png       every property over the SVE fiber fraction, with the
                                   per-sample quadratic fit
    experiment_comparison.csv      with --experiment: per test the measured mean, std, n,
                                   the SVE mean and std, their ratio, and phi*, the fiber
                                   fraction at which the pooled fit meets the measured mean

--experiment: a CSV (``#`` comment lines) with columns property (a column of
elastic_ensemble.csv, e.g. E_x), test, mean, std, n, source; std and n may be empty.
Drawn as mean (line) and specimen scatter +- std (band). The SVE spread is not the
coupon scatter (a coupon averages over very many SVEs): compare means, and phi*
against the measured fiber fraction.
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import gaussian_kde  # noqa: E402

from fftjax.utils.plotting import plasma_colors, save_figure, use_style  # noqa: E402

# column -> (label, scale to the plotted unit); z along the fibers (parallel), x, y perpendicular
PROPS = {
    "E_z":   (r"$E_\parallel$ [GPa]", 1e-3),
    "E_x":   (r"$E_\perp$ [GPa]", 1e-3),
    "G_xy":  (r"$G_{\perp\perp}$ [GPa]", 1e-3),
    "G_zx":  (r"$G_{\parallel\perp}$ [GPa]", 1e-3),
    "nu_xy": (r"$\nu_{\perp\perp}$ [-]", 1.0),
    "nu_zx": (r"$\nu_{\parallel\perp}$ [-]", 1.0),
}
AXES = r"$\parallel$: along the fibers (z), $\perp$: across (x, y)"
PHI = ("phi_grid", (r"$\varphi$ [-]", 1.0))


def load(path: Path) -> tuple[list[str], dict[str, dict[str, np.ndarray]]]:
    with path.open() as f:
        rows = list(csv.DictReader(f))
    samples = list(dict.fromkeys(r["sample"] for r in rows))
    keys = [PHI[0], *PROPS]
    data = {s: {k: np.array([float(r[k]) for r in rows if r["sample"] == s]) for k in keys} for s in samples}
    return samples, data


def load_experiment(path: Path | None) -> list[dict]:
    if path is None:
        return []
    with path.open() as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith("#")))
    for r in rows:
        r["mean"] = float(r["mean"])
        r["std"] = float(r["std"]) if r["std"] else None
        r["n"] = int(r["n"]) if r["n"] else None
    return rows


EXP_STYLE = ["-", "--", "-.", ":"]


def draw_experiment(ax, exp: list[dict], key: str, scale: float, vertical: bool) -> None:
    for k, e in enumerate(r for r in exp if r["property"] == key):
        ls = EXP_STYLE[k % len(EXP_STYLE)]
        m = e["mean"] * scale
        lab = f"{e['test']} ({e['source']}): {m:.3g}" + (f" ± {e['std'] * scale:.2g}" if e["std"] else "")
        (ax.axvline if vertical else ax.axhline)(m, color="k", lw=1.0, ls=ls, label=lab)
        if e["std"]:
            lo, hi = (e["mean"] - e["std"]) * scale, (e["mean"] + e["std"]) * scale
            (ax.axvspan if vertical else ax.axhspan)(lo, hi, color="k", alpha=0.08, lw=0)


def density(samples, data, col, out: Path, exp: list[dict]) -> None:
    fig, axs = plt.subplots(2, 4, figsize=(13, 6))
    for ax, (key, (label, scale)) in zip(axs.flat, [PHI, *PROPS.items()]):
        pooled = np.concatenate([data[s][key] for s in samples]) * scale
        x = np.linspace(pooled.min(), pooled.max(), 300)
        pad = 0.1 * (x[-1] - x[0])
        x = np.linspace(x[0] - pad, x[-1] + pad, 300)
        for s, c in zip(samples, col):
            v = data[s][key] * scale
            ax.plot(x, gaussian_kde(v)(x), color=c, lw=1.5,
                    label=f"{s}: {v.mean():.3g} ± {v.std(ddof=1):.2g}")
            ax.axvline(v.mean(), color=c, lw=0.8, ls=":")
        draw_experiment(ax, exp, key, scale, vertical=True)
        lo, hi = ax.get_xlim()
        ax.set_xlim(min(lo, x[0]), max(hi, x[-1]))
        ax.set_xlabel(label)
        ax.set_ylabel("density [-]")
        ax.set_yticks([])
        ax.set_ylim(0, 1.45 * ax.get_ylim()[1])      # room for the legend above the curves
        ax.legend(fontsize=6.5, loc="upper left", frameon=False)
    axs.flat[-1].axis("off")
    n = sum(len(data[s][PHI[0]]) for s in samples)
    fig.suptitle(f"Homogenized elastic properties, {n} SVEs (mean ± std per sample); {AXES}", fontsize=10)
    fig.tight_layout()
    save_figure(fig, out)


def pooled_fit(samples, data, key: str) -> np.ndarray:
    phi = np.concatenate([data[s][PHI[0]] for s in samples])
    v = np.concatenate([data[s][key] for s in samples])
    return np.polyfit(phi, v, 2)


def phi_star(p: np.ndarray, value: float) -> float:
    """Fiber fraction in [0, 1] at which the quadratic fit p meets value (nan if none)."""
    q = p.copy()
    q[-1] -= value
    r = [x.real for x in np.roots(q) if abs(x.imag) < 1e-12 and 0.0 <= x.real <= 1.0]
    return min(r) if r else float("nan")


def over_phi(samples, data, col, out: Path, exp: list[dict]) -> None:
    fig, axs = plt.subplots(2, 3, figsize=(12, 7))
    for ax, (key, (label, scale)) in zip(axs.flat, PROPS.items()):
        for s, c in zip(samples, col):
            phi, v = data[s][PHI[0]], data[s][key] * scale
            ax.plot(phi, v, "o", ms=2.5, color=c, alpha=0.5, mec="none")
            p = np.polyfit(phi, v, 2)
            xs = np.linspace(phi.min(), phi.max(), 100)
            r = v - np.polyval(p, phi)
            ax.plot(xs, np.polyval(p, xs), color=c, lw=1.5,
                    label=f"{s}: scatter about fit ± {r.std(ddof=3):.2g} {label.split('[')[1][:-1]}")
        draw_experiment(ax, exp, key, scale, vertical=False)
        ax.set_xlabel(PHI[1][0])
        ax.set_ylabel(label)
        ax.legend(fontsize=6.5, frameon=False)
    fig.suptitle("Elastic properties over the SVE fiber fraction (lines: quadratic fit per sample"
                 + ("; black: tests, mean ± std" if exp else "") + f")\n{AXES}", fontsize=10)
    fig.tight_layout()
    save_figure(fig, out)


def compare(samples, data, exp: list[dict], out: Path) -> None:
    rows = []
    for e in exp:
        key = e["property"]
        v = np.concatenate([data[s][key] for s in samples])
        rows.append({"property": key, "test": e["test"], "source": e["source"],
                     "exp_mean": e["mean"], "exp_std": e["std"], "exp_n": e["n"],
                     "sve_mean": v.mean(), "sve_std": v.std(ddof=1), "sve_over_exp": v.mean() / e["mean"],
                     "phi_star": phi_star(pooled_fit(samples, data, key), e["mean"])})
    with out.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    phi = np.concatenate([data[s][PHI[0]] for s in samples])
    print(f"SVE phi: {phi.mean():.3f} ± {phi.std(ddof=1):.3f}")
    for r in rows:
        print(f"  {r['property']:6s} {r['test']:32s} {r['source']:8s} exp {r['exp_mean']:10.4g}  "
              f"SVE {r['sve_mean']:10.4g} ± {r['sve_std']:.3g}  ratio {r['sve_over_exp']:.3f}  phi* {r['phi_star']:.3f}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path, help="output folder of solve_elastic_ensemble.py")
    p.add_argument("--experiment", type=Path, help="CSV of measured properties (see above)")
    args = p.parse_args()
    samples, data = load(args.folder / "elastic_ensemble.csv")
    exp = load_experiment(args.experiment)
    use_style()
    col = plasma_colors(len(samples))
    density(samples, data, col, args.folder / "elastic_ensemble_density.png", exp)
    over_phi(samples, data, col, args.folder / "elastic_ensemble_phi.png", exp)
    if exp:
        compare(samples, data, exp, args.folder / "experiment_comparison.csv")
    print(f"-> {args.folder / 'elastic_ensemble_density.png'}, {args.folder / 'elastic_ensemble_phi.png'}")


if __name__ == "__main__":
    main()
