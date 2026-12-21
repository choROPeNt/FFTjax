"""
Damage-dependent gas permeation of SVEs whose fracture run spr_simulate.py already
wrote, from <output>/<cure|nocure>/sve_<index>/fracture.h5 (no fracture rerun).

Steady permeation div(P grad p) = 0 with P = (1 - h) P_phase + h P_cr, the crack
indicator h(d) = post.fields.crack_indicator (shifted smoothstep, 0 below d_cr, 1 at
d = 1) and the contrast c = P_cr / P_matrix. P_phase: matrix 1, ``P_fiber``,
``P_interphase`` (x P_matrix). h only in matrix and interphase: fibers keep P_fiber
whatever their damage (with ``Gc: matrix`` the phase field runs through them).
Three solves under unit mean gradients along x, y, z give the columns of P_eff (the
negative mean flux), relative to P_matrix; diagonal also dimensional (He in neat
epoxy, own breakthrough measurement: 3.0e-16 mol/(m s Pa), range 2.3-3.0e-16).
One voxel along z (fibers): P_zz is the arithmetic mean of P.

Two ways to a contrast:
- direct (``contrasts``): one solve per c. CG with the mean-K Laplacian
  preconditioner stalls past c ~ 1e4 (condition ~ c / P_fiber: 1e6 did not
  converge in 40 000 iterations on the 216^2 hexagonal cell).
- extrapolated (``extrapolate``): P(c) = P_0 + c G, with P_0 the uncracked cell and
  G the conductance of the crack network alone, K = max(h, f) everywhere (fibers
  and uncracked matrix at a floor f). Isolated crack pieces in the floor medium
  also raise its conductance, by O(f): an artifact that c G would blow up (x1.5 at
  c = 1e4 on the not yet connected hexagonal crack). So G(f) - f at f = G_floor and
  G_floor / 10, extrapolated linearly to f = 0, per column of the tensor. A
  connected crack keeps G_0 > 0; where G_0 is below half its value at G_floor / 10
  the crack is taken as not connected along that direction and the column repeats
  the largest direct contrast (P stays finite as c grows). method: "extrapolated"
  if connected along x or y, else "saturated"; ``connected`` lists the directions
  (z, along the prismatic crack, whenever h > 0).
Boundary conditions: periodic, or mirrored (``permeation.mirror`` or ``--mirror``, axes
out of "xy"). A crack that crosses the window with its two ends at different lateral
positions does not meet its periodic image: a matrix ligament remains at the cell
boundary and P saturates although the window is cracked through. Mirrored along the
flow direction the cell is extended by its mirror image (even extension, twice the grid
along that axis) and solved periodically. The pressure fluctuation is then odd about
the two mirror planes, so the pressure is uniform on the faces normal to the flow, as
in a permeation test, and a crack that reaches both faces is a through path. For the
gradient along a mirrored axis the faces carry a fixed pressure, for a gradient normal
to it no flux: with ``mirror: y`` read P_yy as the through-flow value and P_xx as that
of a cell with impermeable walls. The outputs then hold the mirrored fields.
``permeation.directions`` (default "xyz") limits the gradient directions that are solved,
"y" must be among them. The columns of the others are NaN in the csv.

P_fiber = 0 leaves the pressure in each fiber undetermined and CG stalls (20 000
iterations); 1e-3 converges in ~190 and changes P_0 by 0.6 %.

    python scripts/paper/spr_permeation.py output/paper/spr_hex_small/spr_simulate.yaml --indices 0

Writes sve_<index>/permeation.csv (increment, eps_xx, sigma_xx, mean h, h > 0 area,
contrast, method, connected, P_ij relative, P_ii dimensional, CG iterations, converged) and
permeation.h5|.xdmf (pressure, flux along y at ``field_contrast``, h, d).
Increments: every ``--every``-th, the peak of <sigma_xx>, and all after the peak.
"""
import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Any, cast

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import fftjax.utils.precision  # noqa: F401,E402 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

import h5py  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from fftjax.operators.green import build_freq_grid  # noqa: E402
from fftjax.post.fields import crack_indicator, scalar_potential_field, vector_field_to_grid  # noqa: E402
from fftjax.solvers.elliptic.scalar import ScalarTransportSolver  # noqa: E402
from fftjax.utils.config import config_maxiter_lin, load_config  # noqa: E402
from fftjax.utils.devices import configure_devices  # noqa: E402
from fftjax.utils.io.xdmf_writer import IncrementalWriter  # noqa: E402

MATRIX, FIBER, INTERPHASE = 0, 1, 2
AX = "xyz"
COMPONENTS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
P_MATRIX_HE_EPOXY = 3.0e-16   # mol/(m s Pa), own He breakthrough measurement on neat epoxy
EYE = jnp.eye(3)


def read_fracture(path: Path):
    """(phase (Nx, Ny), [(increment, t, sigma_xx, d (Nx, Ny))]) from a fracture.h5."""
    with cast(Any, h5py.File(path, "r")) as f:   # h5py types f[key] too loosely to index
        keys = sorted(k for k in f if k.startswith("increment_"))
        # Stored (z, y, x): transposed to (x, y), z = 1. Static, linked into written increments.
        phase = np.asarray(f[keys[-1]]["phase"])[0].T.astype(int)
        steps = []
        for k in keys:
            g = f[k]
            steps.append((int(k.split("_")[1]), float(g.attrs["time"]),
                          float(np.mean(g["stress"][..., 0])), np.asarray(g["damage"])[0].T))
    return phase, steps


def mirrored(a: np.ndarray, axes: str) -> np.ndarray:
    """``a`` (Nx, Ny) extended by its mirror image along every axis in ``axes`` ("x", "y")."""
    for ax in axes:
        k = AX.index(ax)
        a = np.concatenate([a, np.flip(a, axis=k)], axis=k)
    return a


def chosen(steps, every: int, every_post: int = 1) -> list[int]:
    """Positions in ``steps``: every ``every``-th up to the stress peak, the peak, every
    ``every_post``-th after it, and the last."""
    sig = np.array([s[2] for s in steps])
    k = int(np.argmax(sig))
    return sorted(set(range(0, k, every)) | set(range(k, len(steps), every_post)) | {len(steps) - 1})


DIRECTIONS = (0, 1, 2)   # gradient directions solved, set from permeation.directions


def permeability(solver, K_flat: np.ndarray, warm=None):
    """(P_eff (3, 3), iterations (3,), converged, y-solution, starts): column j from a unit
    gradient along j. ``warm``: the ``starts`` of an earlier call on a nearby K (a lower
    contrast, the previous increment), the CG start per direction; None = from zero.
    Columns of directions not in DIRECTIONS stay NaN (0 iterations, no start)."""
    K = jnp.asarray(K_flat)[None, None, :] * EYE[:, :, None]
    P, it, ok, sols, starts = np.full((3, 3), np.nan), [], True, [], []
    for j in range(3):
        if j not in DIRECTIONS:
            it.append(0)
            starts.append(None)
            sols.append(None)
            continue
        s = solver.solve(K, EYE[j], warm=None if warm is None else warm[j])
        P[:, j] = -np.asarray(jnp.mean(s.flux, axis=1))
        it.append(int(s.status.iterations))
        ok = ok and bool(s.status.converged)
        starts.append((s.potential, s.grad_bar))
        sols.append(s)
    return P, tuple(it), ok, sols[1], starts


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config", type=Path, help="the spr_simulate config of the fracture run")
    p.add_argument("--indices", type=int, nargs="+", required=True)
    p.add_argument("--cure", action="store_true", help="read the cure/ run (default nocure/)")
    p.add_argument("--every", type=int, default=20, help="every n-th increment before the peak")
    p.add_argument("--every-post", type=int, default=1, help="every n-th increment after the peak")
    p.add_argument("--tag", default="", help="suffix of the outputs, permeation_<tag>.csv|.h5: "
                   "keeps the runs of a parameter sweep apart (default: permeation.csv|.h5)")
    p.add_argument("--mirror", default=None, choices=["", "x", "y", "xy"],
                   help="mirror the cell along these axes before the solve "
                   "(default: permeation.mirror of the config, else periodic)")
    args = p.parse_args()

    cfg = load_config(args.config)
    pcfg, gcfg = cfg.get("permeation", {}), cfg["geometry"]
    contrasts = [float(c) for c in pcfg.get("contrasts", [1e2, 1e4])]
    extrapolate = [float(c) for c in pcfg.get("extrapolate", [1e6, 1e8, 1e9, 1e10])]
    field_contrast = float(pcfg.get("field_contrast", max(contrasts)))
    d_cr = float(pcfg.get("d_cr", 0.9))
    P_fiber = float(pcfg.get("P_fiber", 1e-3))
    G_floor = float(pcfg.get("G_floor", 1e-4))
    P_m = float(pcfg.get("P_matrix", P_MATRIX_HE_EPOXY))
    mirror = str(pcfg.get("mirror", "") or "") if args.mirror is None else args.mirror
    global DIRECTIONS
    DIRECTIONS = tuple(AX.index(a) for a in str(pcfg.get("directions", "xyz")))
    if 1 not in DIRECTIONS:
        raise SystemExit("permeation.directions must contain y (the fields are written for it)")
    eps_xx = float(cfg["fracture"]["eps_xx"])
    out = Path(cfg["output"]) / ("cure" if args.cure else "nocure")
    name = f"permeation_{args.tag}" if args.tag else "permeation"

    for idx in args.indices:
        sdir = out / f"sve_{idx:04d}"
        phase, steps = read_fracture(sdir / "fracture.h5")
        dx = float(gcfg["window_um"]) * 1e-3 / phase.shape[0]
        phase = mirrored(phase, mirror)
        Nx, Ny = phase.shape
        n, L = (Nx, Ny, 1), (Nx * dx, Ny * dx, dx)
        print(f"SVE {idx}: grid {n}  {len(steps)} increments  P_m = {P_m:.3g} mol/(m s Pa)  d_cr {d_cr}  "
              f"P_fiber {P_fiber:g}  mirror {mirror or '-'}\n  direct {contrasts}  extrapolated {extrapolate}  G_floor {G_floor:g}")
        print(f"Devices: {configure_devices(cfg, n)}")

        solver = ScalarTransportSolver(n, build_freq_grid(n, L), None, float(pcfg.get("toler_lin", 1e-6)),
                                       config_maxiter_lin(pcfg, 20000))
        P_phase = np.array([1.0, P_fiber, float(pcfg.get("P_interphase", 1.0))])
        base = P_phase[phase.reshape(-1)]
        # Cracks open in every non-fiber phase: matrix and interphase (debonding).
        polymer = (phase != FIBER).reshape(-1)
        P0, it0, ok0, _, start0 = permeability(solver, base)
        print(f"  uncracked: P_xx {P0[0, 0]:.4g}  P_yy {P0[1, 1]:.4g}  P_zz {P0[2, 2]:.4g}  "
              f"it {it0}  converged {ok0}")

        rows = []
        t_all = time.perf_counter()
        # Warm starts (permeation.warm_start, default on). Direct solves: the first
        # contrast of an increment from the last cracked increment at that contrast (the
        # uncracked cell before any), each further contrast from the one below it. Crack
        # network solves: floor f1 from the previous increment, f2 from f1.
        use_warm = bool(pcfg.get("warm_start", True))
        last_direct = start0 if use_warm else None
        last_G = None

        def row(inc, t, sig, h, c, method, connected, P, it, ok):
            r = {"increment": inc, "eps_xx": t * eps_xx, "sigma_xx": sig,
                 "h_mean": float(h.mean()), "h_area": float(np.mean(h > 0)),
                 "contrast": c, "method": method, "connected": connected}
            r.update({f"P_{AX[i]}{AX[j]}": P[i, j] for i, j in COMPONENTS})
            r.update({f"P_{a}{a}_dim": P[k, k] * P_m for k, a in enumerate(AX)})
            r.update({f"iter_{a}": it[k] for k, a in enumerate(AX)})
            r["converged"] = ok
            rows.append(r)

        with IncrementalWriter(str(sdir / name), grid_shape=n, grid_length=L,
                               static_fields={"phase": phase.reshape(n).astype(np.float32)}) as w:
            for pos in chosen(steps, args.every, args.every_post):
                inc, t, sig, d = steps[pos]
                d = mirrored(d, mirror)
                h = np.where(polymer, np.asarray(crack_indicator(d.reshape(-1), d_cr)), 0.0)
                t0 = time.perf_counter()
                if not h.any():
                    # No crack: every contrast gives the uncracked cell.
                    for c in contrasts + extrapolate:
                        row(inc, t, sig, h, c, "uncracked", "", P0, it0, ok0)
                    print(f"  inc {inc:4d}  eps {100 * t * eps_xx:.3f} %  sigma {sig:6.2f}  no crack", flush=True)
                    continue
                line = []
                chain = last_direct
                Pd = P0   # replaced by the largest direct contrast below
                for k_c, c in enumerate(contrasts):
                    P, it, ok, s, chain_new = permeability(solver, base + h * (c - base), chain)
                    if use_warm:
                        chain = chain_new
                        if k_c == 0:
                            last_direct = chain_new
                    row(inc, t, sig, h, c, "direct", "", P, it, ok)
                    line.append(f"c {c:.0e}: {P[0, 0]:.4g}/{P[1, 1]:.4g} ({it[1]} it{'' if ok else ' NOT CONV'})")
                    if c == max(contrasts):
                        Pd = P
                    if c == field_contrast:
                        w.write_increment(inc, {
                            "pressure": scalar_potential_field(s.potential, s.grad_bar, n, L),
                            "flux": vector_field_to_grid(s.flux, n).astype(np.float64),
                            "crack_indicator": h.reshape(n).astype(np.float32),
                            "damage": d.reshape(n).astype(np.float32)}, time=t * eps_xx)
                f1, f2 = G_floor, G_floor / 10.0
                PG1, it1, ok1, _, startG = permeability(solver, np.maximum(h, f1), last_G)
                PG2, itG, ok2, _, _ = permeability(solver, np.maximum(h, f2), startG if use_warm else None)
                if use_warm:
                    last_G = startG
                okG = ok1 and ok2
                # Floor subtracted from the diagonal, then linear in f to f = 0.
                g1, g2 = PG1 - f1 * np.eye(3), PG2 - f2 * np.eye(3)
                G = (f1 * g2 - f2 * g1) / (f1 - f2)
                np.fill_diagonal(G, np.maximum(np.diag(G), 0.0))
                connected = [bool(G[k, k] > 0.5 * g2[k, k]) for k in range(3)]
                tag = "".join(a for a, cn in zip(AX, connected) if cn)
                method = "extrapolated" if connected[0] or connected[1] else "saturated"
                cmax = max(contrasts)
                for c in extrapolate:
                    P = np.where(connected, P0 + c * G, Pd)
                    row(inc, t, sig, h, c, method, tag, P, itG, okG)
                # Check: the extrapolation at the largest direct contrast.
                ratio = (P0[1, 1] + cmax * G[1, 1]) / Pd[1, 1]
                print(f"  inc {inc:4d}  eps {100 * t * eps_xx:.3f} %  sigma {sig:6.2f}  h {h.mean():.4f} "
                      f"(>0 {np.mean(h > 0):.4f})  P_xx/P_yy  " + "  ".join(line)
                      + f"  G {G[0, 0]:.3g}/{G[1, 1]:.3g} connected {tag or '-'} ({itG[1]} it{'' if okG else ' NOT CONV'})"
                      f"  extrap/direct at {cmax:.0e}: {ratio:.3f}  {time.perf_counter() - t0:.0f} s", flush=True)
        with (sdir / f"{name}.csv").open("w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        print(f"-> {sdir / f'{name}.csv'}  ({time.perf_counter() - t_all:.0f} s, "
              f"{sum(not r['converged'] for r in rows)} rows not converged)")


if __name__ == "__main__":
    main()
