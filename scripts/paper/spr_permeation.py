"""
Damage-dependent gas permeation of SVEs whose fracture run spr_simulate.py already
wrote, from <output>/<cure|nocure>/sve_<index>/fracture.h5 (no fracture rerun).

Steady permeation div(P grad p) = 0 under a unit pressure gradient along x and y,
in matrix and interphase P = P_matrix [(1 - h) + h c] with the crack indicator h(d) =
post.fields.crack_indicator (shifted smoothstep, 0 below d_cr, 1 at d = 1) and the
contrast c = P_crack / P_matrix; fibers P_fiber * P_matrix whatever their damage
(with ``Gc: matrix`` the phase field runs through them). P_xx, P_yy relative to
P_matrix and dimensional (He in neat epoxy, HM-EP-1, Hochschule Muenchen 2023:
3.0e-16 mol/(m s Pa), range 2.3-3.0e-16).

Two ways to a contrast:
- direct (``contrasts``): one solve per c. CG with the mean-K Laplacian
  preconditioner stalls past c ~ 1e4 (condition ~ c / P_fiber: 1e6 did not
  converge in 40 000 iterations on the 216^2 hexagonal cell).
- extrapolated (``extrapolate``): P(c) = P_0 + c G, with P_0 the uncracked cell and
  G the conductance of the crack network alone, K = max(h, f) everywhere (fibers
  and uncracked matrix at a floor f). Isolated crack pieces in the floor medium
  also raise its conductance, by O(f): an artifact that c G would blow up (x1.5 at
  c = 1e4 on the not yet connected hexagonal crack). So G(f) - f at f = G_floor and
  G_floor / 10, extrapolated linearly to f = 0. A connected crack keeps G_0 > 0;
  where G_0 is below half its value at G_floor / 10 the crack is taken as not
  connected and the extrapolated rows repeat the largest direct contrast
  (method "saturated": P stays finite as c grows).
P_fiber = 0 leaves the pressure in each fiber undetermined and CG stalls (20 000
iterations); 1e-3 converges in ~190 and changes P_0 by 0.6 %.

    python scripts/paper/spr_permeation.py output/paper/spr_hex_small/spr_simulate.yaml --indices 0

Writes sve_<index>/permeation.csv (increment, eps_xx, sigma_xx, mean h, h > 0 area,
contrast, method, P_xx, P_yy relative and dimensional, CG iterations, converged) and
permeation.h5|.xdmf (pressure, flux along y at ``field_contrast``, h, d).
Increments: every ``--every``-th, the peak of <sigma_xx>, and all after the peak.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import utils.precision  # noqa: F401,E402 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)

import h5py  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from operators.green import build_freq_grid  # noqa: E402
from post.fields import crack_indicator, scalar_potential_field, vector_field_to_grid  # noqa: E402
from solvers.elliptic.scalar import ScalarTransportSolver  # noqa: E402
from utils.config import load_config  # noqa: E402
from utils.devices import configure_devices  # noqa: E402
from utils.io.xdmf_writer import IncrementalWriter  # noqa: E402

MATRIX, FIBER = 0, 1
P_MATRIX_HE_EPOXY = 3.0e-16   # mol/(m s Pa), HM-EP-1 data sheet
EYE = jnp.eye(3)


def read_fracture(path: Path):
    """(phase (Nx, Ny), [(increment, t, sigma_xx, d (Nx, Ny))]) from a fracture.h5."""
    with h5py.File(path, "r") as f:
        keys = sorted(k for k in f if k.startswith("increment_"))
        # Stored (z, y, x): transposed to (x, y), z = 1. Static, linked into written increments.
        phase = np.asarray(f[keys[-1]]["phase"])[0].T.astype(int)
        steps = []
        for k in keys:
            g = f[k]
            steps.append((int(k.split("_")[1]), float(g.attrs["time"]),
                          float(np.mean(g["stress"][..., 0])), np.asarray(g["damage"])[0].T))
    return phase, steps


def chosen(steps, every: int) -> list[int]:
    """Positions in ``steps``: every ``every``-th, the stress peak and everything after it."""
    sig = np.array([s[2] for s in steps])
    k = int(np.argmax(sig))
    return sorted(set(range(0, len(steps), every)) | set(range(k, len(steps))))


def permeability(solver, K_flat: np.ndarray):
    """((P_xx, P_yy), (iter_x, iter_y), converged, y-solution) under unit gradients."""
    K = jnp.asarray(K_flat)[None, None, :] * EYE[:, :, None]
    P, it, ok, sol = [], [], True, None
    for j in (0, 1):
        s = solver.solve(K, EYE[j])
        P.append(float(-jnp.mean(s.flux[j])))
        it.append(int(s.status.iterations))
        ok = ok and bool(s.status.converged)
        sol = s
    return tuple(P), tuple(it), ok, sol


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config", type=Path, help="the spr_simulate config of the fracture run")
    p.add_argument("--indices", type=int, nargs="+", required=True)
    p.add_argument("--cure", action="store_true", help="read the cure/ run (default nocure/)")
    p.add_argument("--every", type=int, default=20, help="every n-th increment before the peak")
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
    eps_xx = float(cfg["fracture"]["eps_xx"])
    out = Path(cfg["output"]) / ("cure" if args.cure else "nocure")

    for idx in args.indices:
        sdir = out / f"sve_{idx:04d}"
        phase, steps = read_fracture(sdir / "fracture.h5")
        Nx, Ny = phase.shape
        dx = float(gcfg["window_um"]) * 1e-3 / Nx
        n, L = (Nx, Ny, 1), (Nx * dx, Ny * dx, dx)
        print(f"SVE {idx}: grid {n}  {len(steps)} increments  P_m = {P_m:.3g} mol/(m s Pa)  d_cr {d_cr}  "
              f"P_fiber {P_fiber:g}\n  direct {contrasts}  extrapolated {extrapolate}  G_floor {G_floor:g}")
        print(f"Devices: {configure_devices(cfg, n)}")

        solver = ScalarTransportSolver(n, build_freq_grid(n, L), None, float(pcfg.get("toler_lin", 1e-6)),
                                       int(pcfg.get("maxiter", 20000)))
        base = np.where(phase == FIBER, P_fiber, 1.0).reshape(-1)
        # Cracks open in every non-fiber phase: matrix and interphase (debonding).
        polymer = (phase != FIBER).reshape(-1)
        P0, it0, ok0, _ = permeability(solver, base)
        print(f"  uncracked: P_xx {P0[0]:.4g}  P_yy {P0[1]:.4g}  it {it0}  converged {ok0}")

        rows = []
        t_all = time.perf_counter()

        def row(inc, t, sig, h, c, method, P, it, ok):
            rows.append({"increment": inc, "eps_xx": t * eps_xx, "sigma_xx": sig,
                         "h_mean": float(h.mean()), "h_area": float(np.mean(h > 0)),
                         "contrast": c, "method": method, "P_xx": P[0], "P_yy": P[1],
                         "P_xx_dim": P[0] * P_m, "P_yy_dim": P[1] * P_m,
                         "iter_x": it[0], "iter_y": it[1], "converged": ok})

        with IncrementalWriter(str(sdir / "permeation"), grid_shape=n, grid_length=L,
                               static_fields={"phase": phase.reshape(n).astype(np.float32)}) as w:
            for pos in chosen(steps, args.every):
                inc, t, sig, d = steps[pos]
                h = np.where(polymer, np.asarray(crack_indicator(d.reshape(-1), d_cr)), 0.0)
                t0 = time.perf_counter()
                if not h.any():
                    # No crack: every contrast gives the uncracked cell.
                    for c in contrasts + extrapolate:
                        row(inc, t, sig, h, c, "uncracked", P0, it0, ok0)
                    print(f"  inc {inc:4d}  eps {100 * t * eps_xx:.3f} %  sigma {sig:6.2f}  no crack", flush=True)
                    continue
                line = []
                for c in contrasts:
                    P, it, ok, s = permeability(solver, base + h * (c - base))
                    row(inc, t, sig, h, c, "direct", P, it, ok)
                    line.append(f"c {c:.0e}: {P[0]:.4g}/{P[1]:.4g} ({it[1]} it{'' if ok else ' NOT CONV'})")
                    if c == field_contrast:
                        w.write_increment(inc, {
                            "pressure": scalar_potential_field(s.potential, s.grad_bar, n, L),
                            "flux": vector_field_to_grid(s.flux, n).astype(np.float64),
                            "crack_indicator": h.reshape(n).astype(np.float32),
                            "damage": d.reshape(n).astype(np.float32)}, time=t * eps_xx)
                f1, f2 = G_floor, G_floor / 10.0
                PG1, it1, ok1, _ = permeability(solver, np.maximum(h, f1))
                PG2, itG, ok2, _ = permeability(solver, np.maximum(h, f2))
                okG = ok1 and ok2
                g1 = [P_ - f1 for P_ in PG1]
                g2 = [P_ - f2 for P_ in PG2]
                G = tuple(max((f1 * b - f2 * a) / (f1 - f2), 0.0) for a, b in zip(g1, g2))
                connected = tuple(G[k] > 0.5 * g2[k] for k in (0, 1))
                cmax = max(contrasts)
                direct = next(r for r in rows[::-1] if r["contrast"] == cmax and r["increment"] == inc)
                Pd = (direct["P_xx"], direct["P_yy"])
                for c in extrapolate:
                    P = tuple(P0[k] + c * G[k] if connected[k] else Pd[k] for k in (0, 1))
                    row(inc, t, sig, h, c, "extrapolated" if any(connected) else "saturated", P, itG, okG)
                # Check: the extrapolation at the largest direct contrast.
                ratio = (P0[1] + cmax * G[1]) / Pd[1]
                print(f"  inc {inc:4d}  eps {100 * t * eps_xx:.3f} %  sigma {sig:6.2f}  h {h.mean():.4f} "
                      f"(>0 {np.mean(h > 0):.4f})  P_xx/P_yy  " + "  ".join(line)
                      + f"  G {G[0]:.3g}/{G[1]:.3g} connected {connected} ({itG[1]} it{'' if okG else ' NOT CONV'})"
                      f"  extrap/direct at {cmax:.0e}: {ratio:.3f}  {time.perf_counter() - t0:.0f} s", flush=True)
        with (sdir / "permeation.csv").open("w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        print(f"-> {sdir / 'permeation.csv'}  ({time.perf_counter() - t_all:.0f} s, "
              f"{sum(not r['converged'] for r in rows)} rows not converged)")


if __name__ == "__main__":
    main()
