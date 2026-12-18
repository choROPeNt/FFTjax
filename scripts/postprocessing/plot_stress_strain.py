"""
Homogenized stress-strain curve of one solve_inelastic.py load case.

    python scripts/postprocessing/plot_stress_strain.py RESULT.h5 [--component xx]

Writes next to RESULT.h5: <stem>_stress_strain.csv (mean strain, mean stress, matrix
mean stress, plastic matrix fraction, mean matrix alpha per increment) and
<stem>_stress_strain.png: (a) the curve with the initial elastic slope, (b) the
plastic matrix fraction, (c) alpha at the last increment.
"""
import argparse
import csv
import sys
from pathlib import Path
from typing import Any, cast

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import h5py  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from fftjax.utils.plotting import plasma_colors, save_figure, use_style  # noqa: E402

VOIGT = {"xx": 0, "yy": 1, "zz": 2, "yz": 3, "xz": 4, "xy": 5}


def read_curve(path: Path, k: int, matrix_id: int = 0) -> dict[str, np.ndarray]:
    rows = {key: [] for key in ("eps", "sig", "sig_m", "plastic_fraction", "alpha_m")}
    with cast(Any, h5py.File(path, "r")) as f:   # h5py types f[key] too loosely to index
        incs = sorted(g for g in f if g.startswith("increment_"))
        phase = f[incs[0]]["phase"][()]
        matrix = phase == matrix_id
        for g in incs:
            sig, eps, alpha = f[g]["stress"][()], f[g]["strain"][()], f[g]["strain_p"][()]
            rows["eps"].append(eps[..., k].mean())
            rows["sig"].append(sig[..., k].mean())
            rows["sig_m"].append(sig[..., k][matrix].mean())
            rows["plastic_fraction"].append((alpha[matrix] > 0.0).mean())
            rows["alpha_m"].append(alpha[matrix].mean())
        last_alpha = f[incs[-1]]["strain_p"][()]
    out = {key: np.asarray(v) for key, v in rows.items()}
    out["alpha_last"] = last_alpha
    out["phase"] = phase
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=(__doc__ or "").strip().splitlines()[0])
    p.add_argument("result", type=Path, help="solve_inelastic.py .h5 of one load case")
    p.add_argument("--component", default="xx", choices=list(VOIGT))
    a = p.parse_args()

    c = read_curve(a.result, VOIGT[a.component])
    stem = a.result.with_suffix("")
    with open(f"{stem}_stress_strain.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["eps", "sigma_MPa", "sigma_matrix_MPa", "plastic_matrix_fraction", "alpha_matrix_mean"])
        w.writerows(zip(c["eps"], c["sig"], c["sig_m"], c["plastic_fraction"], c["alpha_m"]))

    use_style()
    col = plasma_colors(3)
    E0 = c["sig"][1] / c["eps"][1]
    fig, ax = plt.subplots(1, 3, figsize=(11.0, 3.4))
    e = 100.0 * c["eps"]

    ax[0].plot(e, c["sig"], "o-", color=col[0], ms=3, label="SVE (homogenized)")
    ax[0].plot(e, c["sig_m"], "-", color=col[1], label="matrix mean")
    lim = c["sig"].max() * 1.15
    e_el = np.array([0.0, lim / E0])
    ax[0].plot(100.0 * e_el, E0 * e_el, "--", color="0.5", lw=1, label=f"elastic, {E0:.0f} MPa")
    ax[0].set_ylim(0.0, lim)
    ax[0].set_xlabel(rf"$\varepsilon_{{{a.component}}}$ [%]")
    ax[0].set_ylabel(rf"$\sigma_{{{a.component}}}$ [MPa]")
    ax[0].set_title("(a) stress-strain", loc="left")
    ax[0].legend(fontsize=7)

    ax[1].plot(e, 100.0 * c["plastic_fraction"], "o-", color=col[0], ms=3)
    ax[1].set_xlabel(rf"$\varepsilon_{{{a.component}}}$ [%]")
    ax[1].set_ylabel("plastic matrix voxels [%]")
    ax[1].set_title("(b) plastic zone", loc="left")

    alpha = np.squeeze(c["alpha_last"])
    alpha = np.ma.masked_where(np.squeeze(c["phase"]) != 0, alpha)
    cmap = plt.get_cmap("plasma").copy()
    cmap.set_bad("0.85")
    vmax = np.quantile(alpha.compressed(), 0.99)
    # The file stores (z, y, x): rows are y, columns x, as ParaView shows it.
    im = ax[2].imshow(alpha, origin="lower", cmap=cmap, vmin=0.0, vmax=vmax)
    fig.colorbar(im, ax=ax[2], fraction=0.046, pad=0.04, label=r"$\alpha$ [-] (99th pct. cap)")
    ax[2].set_xticks([])
    ax[2].set_yticks([])
    ax[2].set_title(rf"(c) $\alpha$ at {e[-1]:.1f} %, fibers grey", loc="left")

    save_figure(fig, f"{stem}_stress_strain.png", dpi=200)
    print(f"Written -> {stem}_stress_strain.csv / .png")
    print(f"E0 {E0:.0f} MPa, sigma at {e[-1]:.1f} %: {c['sig'][-1]:.1f} MPa, "
          f"plastic matrix {100 * c['plastic_fraction'][-1]:.0f} %")


if __name__ == "__main__":
    main()
