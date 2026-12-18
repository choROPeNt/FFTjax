"""
J-integral over crack length of a ct_reference.py run (Schneider, Felber &
Kaestner 2026, Fig. 2c): J_x on several boxes around the crack in the
homogeneous specimen (path independence), crack length a from the d >= 0.9
voxels along the crack row, compared with Gc_num = Gc (1 + (h/l)^2 / 8).

    python benchmark/benchmark_5/ct_jintegral.py output/benchmark/benchmark_5/ct_reference_n256.xdmf

Writes <stem>_J.csv (step, eps_yy, a, J_x and J_y per box) and <stem>_J.png.
Several files (a run and its --restart continuations, in order) are read as
one run, written next to the last one; a step already read is skipped.
"""

import argparse
import csv
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from fftjax.post.jintegral import box_weight, crack_tip, j_integral  # noqa: E402
from fftjax.utils.io.reader import read_increment  # noqa: E402
from fftjax.utils.plotting import save_figure, use_style  # noqa: E402

# (x_range, y_range) of q = 1, in units of the cell edge w; ramp RAMP w. The
# left ramp (0.06-0.10 w) crosses only the broken, stress-free crack band: a box
# from x = 0 holds the crack mouth, where the undegradable frame (k_res = 1)
# meets the crack band, and ends at the cell edge without a ramp. Both add a
# term that grows with the opening and with the box height (J rose linearly,
# 0.91 -> 1.15-1.19 kN/m at n = 128, and spread 7 % between boxes). The right
# end reaches the frame (ramp ends at 0.94 w, before the air at 0.97 w): a box
# ending at 0.70-0.80 w loses the tip once the crack passes it, and J falls to 0.
RAMP = 0.04
BOXES = {"box_x90_y15": ((0.10, 0.90), (0.15, 0.85)),
         "box_x90_y10": ((0.10, 0.90), (0.10, 0.90)),
         "box_x88_y20": ((0.10, 0.88), (0.20, 0.80))}


def main() -> None:
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    p.add_argument("xdmf", type=Path, nargs="+", help="run, then its restarts in order")
    args = p.parse_args()

    last = args.xdmf[-1]
    cell = np.load(last.with_name(last.stem + "_cell.npz"))
    h, l0, Gc = float(cell["h"]), float(cell["l0"]), float(cell["Gc"])
    Gc_num = 1e3 * Gc * (1 + (h / l0) ** 2 / 8)                         # N/m
    todo: list[tuple[int, Path]] = []                    # (step, file); first file wins
    for path in args.xdmf:
        with h5py.File(path.with_suffix(".h5"), "r") as f:
            ks = sorted(int(k.split("_")[1]) for k in map(str, f.keys()) if k.startswith("increment_"))
        done = {k for k, _ in todo}
        todo += [(k, path) for k in ks if k not in done]
    todo = sorted(todo)[1:]                               # the first increment carries no load

    rows = []
    for k, path in todo:
        # read_increment: no n/L root attributes needed, so a crashed or
        # running run is readable; the grid comes from the _cell.npz.
        fld, _ = read_increment(path, k)
        n, w = fld["damage"].shape[:2], float(cell["L"][0])
        f2 = {name: a[:, :, 0] for name, a in fld.items()}
        row = {"step": k, "eps_yy": float(f2["strain"][..., 1].mean()),
               "a_um": 1e3 * h * crack_tip(f2["damage"], n[1] // 2)}
        for name, (xr, yr) in BOXES.items():
            q = box_weight(n, h, (xr[0] * w, xr[1] * w), (yr[0] * w, yr[1] * w), RAMP * w)
            Jx, Jy = 1e3 * j_integral(f2["stress"], f2["strain"], f2["displacement"], h, q)
            row[f"Jx_{name}"], row[f"Jy_{name}"] = float(Jx), float(Jy)
        rows.append(row)
        print(f"step {k:4d}  eps_yy {row['eps_yy']:.4f}  a {row['a_um']:5.1f} um  "
              + "  ".join(f"{row[f'Jx_{b}']:7.1f}" for b in BOXES) + " N/m")

    out = last.with_name(last.stem + "_J")
    with out.with_suffix(".csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    use_style()
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    a = np.array([r["a_um"] for r in rows])
    for name in BOXES:
        ax.plot(a, [r[f"Jx_{name}"] for r in rows], lw=1.2, label=f"J_x, {name}")
    ax.axhline(Gc_num, ls=":", color="0.4", label=f"Gc_num = {Gc_num:.1f} N/m")
    ax.set_xlabel("crack length a [um]")
    ax.set_ylabel("J [N/m]")
    ax.legend(frameon=False)
    save_figure(fig, out.with_suffix(".png"))
    print(f"-> {out}.csv, {out}.png  (Gc_num = {Gc_num:.1f} N/m)")


if __name__ == "__main__":
    main()
