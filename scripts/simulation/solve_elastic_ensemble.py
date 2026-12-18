"""
Homogenized elastic properties of an SVE ensemble: windows of segmented micrographs
(ensemble.npz with fiber instance ``labels``, ``sample``, ``image``, ``phi``).

Geometry by generation.sve.sve_geometry (fiber gap, optional interphase, one voxel
along the fibers z). Five load cases of benchmark 1, each strain-driven in one
component with every other surface traction-free (free_surface_control), one
displacement-CG solve per case (linear elastic: the strain level only scales):

    tension_z      E_z  = sigma_zz / eps_zz,  nu_zx, nu_zy   (along the fibers)
    tension_x      E_x  = sigma_xx / eps_xx,  nu_xy, nu_xz   (transverse)
    compression_x  E_xc (= E_x in linear elasticity: a check)
    shear_xy       G_xy = sigma_xy / gamma_xy                (transverse shear)
    shear_zx       G_zx = sigma_zx / gamma_zx                (axial shear)

SVEs are solved ``batch`` at a time, spread over the devices and vmapped within
each (problems.elastic.solve_elastic_batch).

    python scripts/simulation/solve_elastic_ensemble.py configs/simulation/elastic_ensemble_cf_pa6.yaml
    python scripts/simulation/solve_elastic_ensemble.py <config> --indices 0 1 2 --cases tension_x shear_xy
    python scripts/simulation/solve_elastic_ensemble.py <config> --fields 0 17    # XDMF fields of these SVEs

Writes to <output>/:
    elastic_ensemble.csv          per SVE: index, sample, image, phi, phi_grid, the moduli and
                                  Poisson ratios above, convergence, CG iterations, wall time
    elastic_ensemble_summary.csv  per sample: mean and std of every property
    sve_<index>_<case>.h5|.xdmf   strain/stress fields, only for --fields
SVEs already in elastic_ensemble.csv are skipped unless --overwrite.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import fftjax.utils.precision  # noqa: F401,E402 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from fftjax.generation.sve import FIBER, select_indices, sve_geometry  # noqa: E402
from fftjax.materialmodels.base import MechanicalModel  # noqa: E402
from fftjax.materialmodels.factory import build_material  # noqa: E402
from fftjax.problems.elastic import ElasticIncrement, solve_elastic_batch  # noqa: E402
from fftjax.problems.utils.incremental import IncrementResult  # noqa: E402
from fftjax.problems.utils.loadcases import free_surface_control  # noqa: E402
from fftjax.solvers.batch import batch_layout  # noqa: E402
from fftjax.utils.config import config_maxiter_lin, load_config  # noqa: E402
from fftjax.utils.io.xdmf_writer import IncrementalWriter  # noqa: E402

# name -> (i, j, sign): driven component and its sign; i != j is an engineering shear.
CASES = {
    "tension_z":     (2, 2,  1.0),
    "tension_x":     (0, 0,  1.0),
    "compression_x": (0, 0, -1.0),
    "shear_xy":      (0, 1,  1.0),
    "shear_zx":      (0, 2,  1.0),
}


def eps_bar_for(i: int, j: int, gamma: float) -> jnp.ndarray:
    eps = jnp.zeros((3, 3))
    return eps.at[i, i].set(gamma) if i == j else eps.at[i, j].set(gamma / 2).at[j, i].set(gamma / 2)


def properties(case: str, eps: np.ndarray, sig: np.ndarray) -> dict:
    """Effective constants of one case from the homogenized eps, sigma (3, 3)."""
    if case == "tension_z":
        return {"E_z": sig[2, 2] / eps[2, 2], "nu_zx": -eps[0, 0] / eps[2, 2], "nu_zy": -eps[1, 1] / eps[2, 2]}
    if case == "tension_x":
        return {"E_x": sig[0, 0] / eps[0, 0], "nu_xy": -eps[1, 1] / eps[0, 0], "nu_xz": -eps[2, 2] / eps[0, 0]}
    if case == "compression_x":
        return {"E_xc": sig[0, 0] / eps[0, 0]}
    i, j, _ = CASES[case]
    return {f"G_{case[-2:]}": sig[i, j] / (2.0 * eps[i, j])}


def done_indices(path: Path) -> set[int]:
    if not path.exists():
        return set()
    with path.open() as f:
        return {int(r["index"]) for r in csv.DictReader(f)}


def write_summary(path: Path, out: Path) -> None:
    with path.open() as f:
        rows = list(csv.DictReader(f))
    skip = {"index", "sample", "image", "converged"}
    keys = [k for k in rows[0] if k not in skip and not k.startswith(("cg_", "wall"))]
    summary = []
    for sample in dict.fromkeys(r["sample"] for r in rows):
        sel = [r for r in rows if r["sample"] == sample]
        s = {"sample": sample, "n": len(sel)}
        for k in keys:
            v = np.array([float(r[k]) for r in sel])
            s[f"{k}_mean"], s[f"{k}_std"] = v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0
        summary.append(s)
    with out.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(summary[0]))
        wr.writeheader()
        wr.writerows(summary)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config", type=Path)
    p.add_argument("--indices", type=int, nargs="+", help="SVE indices (default: the config's select)")
    p.add_argument("--cases", nargs="+", choices=list(CASES), default=list(CASES))
    p.add_argument("--batch", type=int, help="SVEs per batched call (default: the config's batch)")
    p.add_argument("--fields", type=int, nargs="*", default=[], help="write XDMF fields for these SVEs")
    p.add_argument("--overwrite", action="store_true", help="redo SVEs already in elastic_ensemble.csv")
    p.add_argument("--output", type=Path, help="output folder (default: the config's output)")
    args = p.parse_args()

    cfg = load_config(args.config)
    gcfg, ecfg = cfg["geometry"], cfg["elastic"]
    materials = [build_material(m, kind=MechanicalModel) for m in ecfg["materials"]]
    gamma = float(ecfg.get("strain", 0.01))
    toler, maxiter_lin = float(ecfg.get("toler_lin", 1e-6)), config_maxiter_lin(ecfg, 2000)
    batch = int(args.batch or ecfg.get("batch", 8))

    ens = np.load(cfg["ensemble"])
    labels = ens["labels"]
    indices = args.indices or select_indices(cfg.get("select", "all"), len(labels))
    out = args.output or Path(cfg["output"])
    out.mkdir(parents=True, exist_ok=True)
    res_csv = out / "elastic_ensemble.csv"
    skip = set() if args.overwrite else done_indices(res_csv)
    todo = [k for k in indices if k not in skip]

    _, n, L = sve_geometry(labels[indices[0]], gcfg)
    nd, per = batch_layout(min(batch, max(len(todo), 1)))
    print(f"Config : {args.config}\nGrid   : {n}  dx = {1e3 * L[0] / n[0]:.4f} um  L = {1e3 * L[0]:.1f} um")
    for i, m in enumerate(materials):
        print(f"  phase {i}: {m}")
    print(f"Cases  : {args.cases}  strain {gamma}  CG toler {toler}")
    print(f"SVEs   : {len(todo)} to run of {len(indices)} ({len(indices) - len(todo)} done) -> {out}")
    print(f"Devices: {jax.default_backend()} x{jax.local_device_count()}: {batch} SVEs per call "
          f"on {nd} device(s), {per} each (vmapped)")

    failed, t_all = 0, time.perf_counter()
    for b0 in range(0, len(todo), batch):
        chunk = todo[b0:b0 + batch]
        geo = [sve_geometry(labels[k], gcfg) for k in chunk]
        assert all(g[1] == n for g in geo), "SVE grids differ"
        phases = jnp.stack([jnp.asarray(g[0].reshape(-1)) for g in geo])
        rows = [{"index": k, "sample": str(ens["sample"][k]), "image": str(ens["image"][k]),
                 "phi": float(ens["phi"][k]), "phi_grid": float(np.mean(g[0] == FIBER)),
                 "converged": True} for k, g in zip(chunk, geo)]
        t0 = time.perf_counter()
        for case in args.cases:
            i, j, sign = CASES[case]
            res = solve_elastic_batch(n, L, phases, materials, eps_bar_for(i, j, sign * gamma),
                                      formulation="displacement", control=free_surface_control(i, j),
                                      toler_lin=toler, maxiter_lin=maxiter_lin)
            jax.block_until_ready(res)
            for m, (k, row) in enumerate(zip(chunk, rows)):
                sol = ElasticIncrement(jax.tree_util.tree_map(lambda x, m=m: x[m], res.solution))
                eps, sig = np.asarray(sol.eps_bar), np.asarray(jnp.mean(sol.sigma, axis=-1))
                row.update(properties(case, eps, sig))
                row[f"cg_{case}"] = int(sol.solution.status.iterations)
                row["converged"] = row["converged"] and bool(sol.converged)
                if k in args.fields:
                    static = {"phase": geo[m][0].reshape(n).astype(np.float32)}
                    with IncrementalWriter(str(out / f"sve_{k:04d}_{case}"), grid_shape=n, grid_length=L,
                                           static_fields=static) as w:
                        w.on_increment(IncrementResult(1, 1.0, 1.0, sol, 0.0))
        wall = (time.perf_counter() - t0) / len(chunk)
        for row in rows:
            row["wall_s"] = wall
            failed += not row["converged"]
        new = not res_csv.exists()
        with res_csv.open("a", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            if new:
                wr.writeheader()
            wr.writerows(rows)
        r = rows[0]
        print(f"[{b0 + len(chunk)}/{len(todo)}] SVE {chunk[0]}..{chunk[-1]}  {wall:.1f} s/SVE  e.g. SVE {r['index']} "
              f"phi {r['phi_grid']:.3f}: " + "  ".join(f"{k} {v:.4g}" for k, v in r.items()
                                                       if k[:2] in ("E_", "G_", "nu")), flush=True)

    if res_csv.exists():
        write_summary(res_csv, out / "elastic_ensemble_summary.csv")
    print(f"\n-> {res_csv}, {out / 'elastic_ensemble_summary.csv'}  ({time.perf_counter() - t_all:.0f} s, "
          f"{failed} SVEs not converged)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
