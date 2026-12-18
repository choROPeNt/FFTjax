"""
Generated (Catalanotti 2016) RVEs as an ensemble.npz for spr_simulate.py: an
idealized reference next to the micrograph SVEs, matched to one of them in fiber
diameter, voxel size and fiber volume fraction (round, equal fibers, non-overlapping
but allowed to touch, as packed, or kept --min-gap-um apart).

Writes <out>/ensemble.npz (labels: fiber instances by nearest center, periodic;
phi, sample, image) and <out>/spr_simulate.yaml: the source config with the
ensemble, window_um and output swapped in.

    python scripts/paper/make_generated_ensemble.py configs/simulation/spr_simulate_288.yaml \
        --like 0 --seeds 0 1 2 3 --out output/paper/spr_generated_288

The packing's cell is near square only: N x M hexagonal start cells (Lx/Ly = 0.96
at 12 d and phi 0.57), so Nx != Ny. spr_simulate takes dx = window_um / Nx for both
axes, which stretches y slightly (1.3 % at 12 d: Ny rounded up to a device multiple).
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import KDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from fftjax.generation.rve import make_random_composite_rve  # noqa: E402
from fftjax.utils.config import load_config  # noqa: E402


def instance_labels(fiber: np.ndarray, centres: np.ndarray, Lx: float, Ly: float) -> np.ndarray:
    """(Nx, Ny) uint16: 0 matrix, k + 1 for voxels nearest (periodically) to center k."""
    Nx, Ny = fiber.shape
    xs = (np.arange(Nx) + 0.5) / Nx * Lx
    ys = (np.arange(Ny) + 0.5) / Ny * Ly
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    tree = KDTree(np.mod(centres, [Lx, Ly]), boxsize=[Lx, Ly])
    _, k = tree.query(np.stack([X[fiber], Y[fiber]], axis=1))
    labels = np.zeros((Nx, Ny), dtype=np.uint16)
    labels[fiber] = k + 1
    return labels


def hex_unit_cell(phi: float, r: float, dx: float) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
    """Smallest periodic hexagonal cell: a x sqrt(3) a, fibers at (0, 0) and the cell
    center. Nx = round(a / dx), Ny = round(sqrt(3) Nx) at the one dx = a / Nx (square
    voxels; the cell is stretched along y by Ny / (sqrt(3) Nx) - 1)."""
    a = r * np.sqrt(2.0 * np.pi / (np.sqrt(3.0) * phi))
    Nx = int(round(a / dx))
    Ny = int(round(np.sqrt(3.0) * Nx))
    dx = a / Nx
    Lx, Ly = a, Ny * dx
    centres = np.array([[0.0, 0.0], [0.5 * Lx, 0.5 * Ly]])
    xs = (np.arange(Nx) + 0.5) * dx
    ys = (np.arange(Ny) + 0.5) * dx
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    fiber = np.zeros((Nx, Ny), dtype=bool)
    for cx, cy in centres:
        ddx = X - cx; ddx -= Lx * np.round(ddx / Lx)
        ddy = Y - cy; ddy -= Ly * np.round(ddy / Ly)
        fiber |= ddx ** 2 + ddy ** 2 < r ** 2
    return fiber, centres, (Lx, Ly)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config", type=Path, help="spr_simulate config whose ensemble SVE is matched")
    p.add_argument("--like", type=int, default=0, help="SVE index matched in phi (default 0)")
    p.add_argument("--phi", type=float, help="fiber volume fraction (default: the --like SVE's)")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--grid-multiple", type=int, default=8, help="Nx, Ny rounded up to this (devices)")
    p.add_argument("--K", type=int, default=15, help="Catalanotti perturbation rounds (0: hexagonal)")
    p.add_argument("--min-gap-um", type=float, default=0.0,
                   help="smallest fiber surface gap in the packing [um] (default 0: may touch)")
    p.add_argument("--size-d", type=float, help="cell size in fiber diameters (default: the ensemble's SVE edge)")
    p.add_argument("--unit-cell", action="store_true",
                   help="smallest hexagonal cell (2 fibers, a x sqrt(3) a) instead of a packing")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    cfg = load_config(args.config)
    src = np.load(cfg["ensemble"])
    settings = json.loads(str(src["settings"]))
    window_um = float(cfg["geometry"]["window_um"])
    w = src["labels"].shape[1] // int(cfg["geometry"].get("coarsen", 1))
    dx = window_um / w                                   # um
    r = 0.5 * window_um / float(settings["sve_edge"])    # um
    phi = args.phi if args.phi is not None else float(src["phi"][args.like])

    labels, phis, images = [], [], []
    shape = Lx = None
    for s in ([0] if args.unit_cell else args.seeds):
        if args.unit_cell:
            fiber, centres, L = hex_unit_cell(phi, r, dx)
            phi_act = float(fiber.mean())
        else:
            phase, n, L, phi_act, centres = make_random_composite_rve(
                phi, r, dx, size_in_r=2.0 * (args.size_d or float(settings["sve_edge"])), K=args.K, seed=s,
                grid_multiple=args.grid_multiple, min_gap=args.min_gap_um)
            fiber = phase[:, :, 0] == 1
        if shape is None:
            shape, Lx = fiber.shape, L[0]
        assert fiber.shape == shape, "the cell depends only on phi and r: same for every seed"
        labels.append(instance_labels(fiber, centres, L[0], L[1]))
        phis.append(phi_act)
        images.append("hex_unit_cell" if args.unit_cell else f"seed_{s}")
        print(f"seed {s}: grid {fiber.shape}  L = {L[0]:.2f} x {L[1]:.2f} um  "
              f"({L[0] / (2 * r):.2f} x {L[1] / (2 * r):.2f} d)  phi {phi_act:.4f}  {len(centres)} fibers")

    args.out.mkdir(parents=True, exist_ok=True)
    ens_path = args.out / "ensemble.npz"
    np.savez_compressed(
        ens_path, labels=np.stack(labels), phi=np.array(phis),
        sample=np.array(["generated"] * len(labels)), image=np.array(images),
        settings=json.dumps({"generator": "hex_unit_cell" if args.unit_cell else "catalanotti_2016", "like": args.like, "phi_target": phi,
                             "r_um": r, "dx_um": dx, "seeds": args.seeds, "K": args.K,
                             "min_gap_um": args.min_gap_um}))

    assert shape is not None and Lx is not None, "no seeds given"
    # Config: the source's text with three values swapped, comments kept.
    text = args.config.read_text()
    for key, value in (("ensemble", f"{ens_path}   # generated, see make_generated_ensemble.py"),
                       ("output", str(args.out))):
        text, k = re.subn(rf"^{key}: .*$", f"{key}: {value}", text, flags=re.M)
        assert k == 1, key
    text, k = re.subn(r"^  window_um: .*$",
                      f"  window_um: {Lx:.4f}       # generated cell along x ({shape[0]} voxels)",
                      text, flags=re.M)
    assert k == 1, "window_um"
    cfg_path = args.out / "spr_simulate.yaml"
    cfg_path.write_text(text)
    print(f"-> {ens_path}\n-> {cfg_path}  (dx = {Lx / shape[0]:.4f} um, source {dx:.4f} um)")


if __name__ == "__main__":
    main()
