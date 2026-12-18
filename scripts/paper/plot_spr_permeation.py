"""
Plot one SVE's permeation results (spr_permeation.py): homogenized response,
P_yy and P_xx over the failure increments, P over the contrast at the last
increment, and the crack indicator and flux at the last written increment.

    python scripts/paper/plot_spr_permeation.py output/paper/spr_hex_small/nocure/sve_0000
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
from matplotlib.colors import LogNorm  # noqa: E402

from fftjax.utils.plotting import plasma_colors, save_figure, use_style  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sve_dir", type=Path)
    p.add_argument("--out", type=Path, help="figure path (default <sve_dir>/permeation.png)")
    args = p.parse_args()

    rows: list[dict[str, Any]] = [dict(r) for r in csv.DictReader((args.sve_dir / "permeation.csv").open())]
    for r in rows:
        for k in ("increment", "eps_xx", "sigma_xx", "contrast", "P_xx", "P_yy", "P_yy_dim", "h_area"):
            r[k] = float(r[k])
    # Full response from fracture.h5 (fracture_curve.csv is missing when the run was stopped).
    with cast(Any, h5py.File(args.sve_dir / "fracture.h5", "r")) as f:   # h5py types f[key] too loosely to index
        ks = sorted(k for k in f if k.startswith("increment"))
        curve = [(float(f[k].attrs["time"]), float(np.mean(f[k]["stress"][..., 0]))) for k in ks]
    incs = sorted({r["increment"] for r in rows})
    by = {(r["increment"], r["contrast"]): r for r in rows}
    contrasts = sorted({r["contrast"] for r in rows})
    last = incs[-1]

    use_style()
    fig, ax = plt.subplots(2, 2, figsize=(10, 8))
    col = plasma_colors(len(contrasts))

    # (a) homogenized response; increments with permeation solves marked.
    a = ax[0, 0]
    # eps_xx = t * eps_max: the scale from any solved increment with t > 0.
    t_of = dict(zip(range(len(curve)), (t for t, _ in curve)))
    ref = next(i for i in incs if t_of[int(i)] > 0)
    scale = by[(ref, contrasts[0])]["eps_xx"] / t_of[int(ref)]
    a.plot([100 * scale * t for t, _ in curve], [s_ for _, s_ in curve], color="0.3", lw=1)
    eps = [100 * by[(i, contrasts[0])]["eps_xx"] for i in incs]
    sig = [by[(i, contrasts[0])]["sigma_xx"] for i in incs]
    a.plot(eps, sig, "o", ms=3, color=col[0], label="permeation solved")
    a.set_xlabel(r"$\bar\varepsilon_{xx}$ [%]")
    a.set_ylabel(r"$\bar\sigma_{xx}$ [MPa]")
    a.legend(loc="lower center")
    a.set_title("(a) transverse tension", loc="left")

    # (b) P_yy (and P_xx) over the failure increments.
    a = ax[0, 1]
    fail = [i for i in incs if by[(i, contrasts[0])]["h_area"] > 0] or incs
    fail = [incs[incs.index(fail[0]) - 1]] + fail if incs.index(fail[0]) > 0 else fail
    for c, cl in zip(contrasts, col):
        a.semilogy(fail, [by[(i, c)]["P_yy"] for i in fail], "o-", ms=3, color=cl,
                   label=f"$c$ = 1e{np.log10(c):.0f}")
    a.semilogy(fail, [by[(i, contrasts[-1])]["P_xx"] for i in fail], "k--", lw=1,
               label=r"$P_{xx}$, all $c$")
    a.set_xlabel("increment [-]")
    a.set_ylabel(r"$P_{yy}/P_m$ [-]")
    a.legend(fontsize=7, ncol=2)
    a.set_title("(b) along the crack, failure increments", loc="left")

    # (c) P over the contrast at the last increment.
    a = ax[1, 0]
    for key, mk, lab in (("P_yy", "o", r"$P_{yy}$ (along the crack)"), ("P_xx", "s", r"$P_{xx}$ (across)")):
        for meth, fill in (("direct", True), ("extrapolated", False), ("saturated", False)):
            pts = [(r["contrast"], r[key]) for r in rows if r["increment"] == last and r["method"] == meth]
            if pts:
                c_, v_ = zip(*pts)
                a.loglog(c_, v_, mk, color=col[0] if key == "P_yy" else col[-1], ms=6,
                         mfc=None if fill else "none", label=f"{lab}, {meth}")
    a.axhline(by[(incs[0], contrasts[0])]["P_yy"], color="0.5", lw=1, ls=":", label="uncracked")
    a.set_xlabel(r"contrast $c = P_{cr}/P_m$ [-]")
    a.set_ylabel(r"$P/P_m$ [-]")
    a.legend(fontsize=7)
    linked = any(r["method"] == "extrapolated" for r in rows if r["increment"] == last)
    a.set_title(f"(c) increment {last:.0f}, crack {'connected' if linked else 'not connected'}", loc="left")

    # (d) crack indicator with the flux magnitude at the written contrast.
    a = ax[1, 1]
    with cast(Any, h5py.File(args.sve_dir / "permeation.h5", "r")) as f:
        key = sorted(k for k in f if k.startswith("increment"))[-1]
        h = np.asarray(f[key]["crack_indicator"])[0]
        q = np.linalg.norm(np.asarray(f[key]["flux"])[0], axis=-1)
    im = a.imshow(q, origin="lower", cmap="plasma", norm=LogNorm(vmin=max(q.max() * 1e-6, q[q > 0].min()), vmax=q.max()))
    a.contour(h, levels=[0.5], colors="w", linewidths=0.6)
    fig.colorbar(im, ax=a, fraction=0.046, pad=0.04, label=r"$|q|$ [-]")
    a.set_xticks([])
    a.set_yticks([])
    a.set_title(f"(d) increment {int(key.split('_')[1])}: flux, grad along $y$ (white: $h$ = 0.5)", loc="left")

    fig.tight_layout()
    out = args.out or args.sve_dir / "permeation.png"
    save_figure(fig, out, dpi=150)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
