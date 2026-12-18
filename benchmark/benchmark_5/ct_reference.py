"""
Homogeneous reference CT specimen of Schneider, Felber & Kaestner (2026,
Eng. Fract. Mech. 112580, Sec. 2.3, Fig. 2): stable mode-I crack growth in a
periodic cell with "air" layers and load-bearing arms (generation.ct_specimen),
for the J-integral verification J = Gc_num = Gc (1 + (h/l)^2 / 8) = 907.1 N/m.

Fig. 2(a): h = 0.39 um (256^2 on w = 100 um), l = 1.56 um (4 h), Gc = 900 N/m,
k_res = 1e-7, E = 210 GPa, nu = 0.3; a0 = 23 um. Air: E * AIR_E (see there), no
driving force; the outer frame has the specimen's stiffness and no driving force
(k_res = 1). Mean eps_yy prescribed, all other mean stresses zero. Small
strain, AT2 + Amor, Fourier-Galerkin (rotated): the paper uses DAMASK at
finite strain with F_22 = 1.01.

    python benchmark/benchmark_5/ct_reference.py [--n 256] [--eps 0.01] [--steps 100]
        [--toler-st 1e-3] [--checkpoint] [--out DIR] [--restart H5 INC]

--restart continues a --checkpoint run from increment INC with the same
increment size, into a new file under --out (the restart increment first).

Writes output/benchmark/benchmark_5/ct_reference_n<n>.h5/.xdmf (+ _stats.npy, _cell.npz).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import fftjax.utils.precision  # noqa: F401,E402 -- side effect: configures JAX (X64 off on TPU, no GPU prealloc)
import jax.numpy as jnp  # noqa: E402
import h5py  # noqa: E402
import numpy as np  # noqa: E402

from fftjax.generation.ct_specimen import AIR, make_ct_cell  # noqa: E402
from fftjax.materialmodels.factory import build_material  # noqa: E402
from fftjax.problems.phasefield_fracture import solve_phasefield_fracture_incremental  # noqa: E402
from fftjax.problems.utils.loadcases import free_surface_control  # noqa: E402
from fftjax.utils.io.reader import read_increment, read_phasefield_fracture_checkpoint  # noqa: E402
from fftjax.utils.io.stats import StatsTable  # noqa: E402
from fftjax.utils.io.xdmf_writer import IncrementalWriter  # noqa: E402
from fftjax.utils.monitor import Monitor  # noqa: E402

UM = 1e-3                     # mm
E, NU, GC, K_RES = 210e3, 0.3, 0.9, 1e-7    # MPa, -, N/mm, -
# Air stiffness / E. The paper's 1e-7 stalls Fourier-Galerkin CG at a relative
# residual ~5e-4 (1e-6: 1.4e-4); 1e-5 still converges to 1e-5 and moves <sigma_yy>
# of the uncracked cell by 0.2 % (64^2: 796.5 vs 795.1 MPa).
AIR_E = 1e-5


def main() -> None:
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    p.add_argument("--n", type=int, default=256, help="voxels per edge (h = w / n)")
    p.add_argument("--w", type=float, default=100.0, help="cell edge [um]")
    p.add_argument("--eps", type=float, default=0.01, help="final mean eps_yy")
    p.add_argument("--steps", type=int, default=100, help="load increments")
    p.add_argument("--toler-lin", type=float, default=1e-4)
    p.add_argument("--toler-st", type=float, default=1e-3,
                   help="staggered tolerance, absolute on max |d change|; 1e-2 for quick tests")
    p.add_argument("--checkpoint", action="store_true",
                   help="also write H and dt per increment, so a crashed run can be restarted")
    p.add_argument("--out", default="output/benchmark/benchmark_5")
    p.add_argument("--log-level", default="increment")
    p.add_argument("--restart", nargs=2, metavar=("H5", "INC"),
                   help="continue a --checkpoint run from increment INC (same --n/--eps/--steps)")
    args = p.parse_args()

    s = args.w / 100.0                                  # geometry scales with w (Sec. 2.4)
    w = args.w * UM
    cell = make_ct_cell(args.n, w, 23 * s * UM, 3.2 * s * UM, 1.6 * s * UM, 28 * s * UM, frame=3.2 * s * UM)
    n = (args.n, args.n, 1)
    h = w / args.n
    L = (w, w, h)
    l0 = 4 * h
    print(f"Grid   : {n}  h = {h / UM:.3f} um  l0 = {l0 / UM:.3f} um  Gc_num = "
          f"{1e3 * GC * (1 + (h / l0) ** 2 / 8):.1f} N/m")

    mat = {"model": "isotropic_elastic", "nu": NU, "Gc": GC}
    materials = [build_material({**mat, "E": E, "k_res": K_RES, "name": "specimen"}),
                 build_material({**mat, "E": E, "k_res": 1.0, "name": "frame"}),
                 build_material({**mat, "E": E * AIR_E, "k_res": 1.0, "name": "air"})]
    phase = jnp.asarray(cell.phase.reshape(-1))
    # Initial crack: d = 1 and H far above Gc / (2 l0). d_init too, since the hybrid
    # history keeps H only where d >= d_thres and would otherwise reset it.
    crack = cell.crack.reshape(-1)
    H_init = jnp.asarray(np.where(crack, 1e3 * GC / l0, 0.0))
    d_init = jnp.asarray(crack.astype(float))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"ct_reference_n{args.n}"
    np.savez(stem.with_name(stem.name + "_cell.npz"), phase=cell.phase, crack=cell.crack, L=cell.L,
             tip=cell.tip, h=h, l0=l0, Gc=GC, E=E, nu=NU)
    dt = 1.0 / args.steps
    stepping: dict = {"stepping": "fixed", "dt_step": dt}
    restart = None
    src, inc = Path(), 0
    if args.restart:
        src, inc = Path(args.restart[0]).with_suffix(".h5"), int(args.restart[1])
        if src.resolve() == stem.with_suffix(".h5").resolve():
            raise SystemExit(f"--restart {src} is this run's own output: give a different --out")
        restart = read_phasefield_fracture_checkpoint(src, inc, n)
        if not np.array_equal(np.asarray(restart["phase"]).reshape(-1).astype(int),
                              cell.phase.reshape(-1).astype(int)):
            raise SystemExit(f"--restart {src} has a different geometry (--n/--w)")
        if restart["t"] >= 1.0 - 1e-12:
            raise SystemExit(f"increment {inc} of {src} is at t = 1: nothing left")
        d_init, H_init = jnp.array(restart["d"]), jnp.array(restart["H"])
        # automatic stepping (a restart needs it) with dt pinned = the fixed run's increments
        stepping = {"stepping": "automatic", "dt_init": dt, "dt_max": dt, "dt_min": dt * 1e-3,
                    "factor_inc": 1.0, "t_start": restart["t"], "first_step": inc + 1,
                    "eps_init": jnp.array(restart["eps"])}
        print(f"Restart: {src} increment {inc}  t = {restart['t']:.6f}  "
              f"d_max = {float(np.max(restart['d'])):.4f}  dt = {dt:.6g}")
    stats = StatsTable()
    static = {"phase": cell.phase.reshape(n).astype(np.float32)}
    with Monitor(level=args.log_level), IncrementalWriter(str(stem), grid_shape=n, grid_length=L,
                                                         static_fields=static, checkpoint=args.checkpoint) as wr:
        if restart is not None:
            # the restart state as this file's first increment: a self-contained continuation
            fields_k, attrs_k = read_increment(src, inc)
            wr.write_increment(inc, fields_k, time=restart["t"],
                               attrs={k: v for k, v in attrs_k.items() if k != "time"} or None)
        solve_phasefield_fracture_incremental(
            n, L, phase, materials, jnp.zeros((3, 3)).at[1, 1].set(args.eps), l0, None,
            d_init=d_init, H_init=H_init, **stepping,
            formulation="fourier_galerkin", scheme="rotated", control=free_surface_control(1, 1),
            toler_lin=args.toler_lin, maxiter_lin=2000, toler_helm=1e-6, maxiter_helm=2000,
            toler_st_abs=args.toler_st, maxiter_st=500, observers=[wr, stats])
    stats.write(stem.with_name(stem.name + "_stats.npy"))
    with h5py.File(stem.with_suffix(".h5"), "a") as f:          # for utils.io.reader.read_xdmf
        f.attrs["n"] = np.array(n, dtype=int)
        f.attrs["L"] = np.array(L, dtype=float)
    print(f"-> {stem}.h5 / .xdmf  (air fraction {np.mean(cell.phase == AIR):.3f})")


if __name__ == "__main__":
    main()
