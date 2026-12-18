"""
Active learning of one fracture property over the micrograph SVEs.

The pool is the ensemble of spr_active_learning.py; the inputs of the surrogate
are the first --dims PCA scores of its reduced.npz (the fiber arrangement) and
the fiber volume content phi. Loop:

1. --n-init SVEs by farthest-point sampling in the min-max normalized input space
   (first one nearest the pool center), simulated with spr_simulate.py.
2. Exact GP (learning.GPSurrogate, Matern 5/2) on the simulated SVEs.
3. The pool SVE with the largest posterior variance is simulated next (--batch per
   round); its prediction from before the simulation is kept as an honest test.
4. Back to 2, --iters rounds.

A rerun continues: SVEs already in the simulation's results.csv are not simulated
again, and history.csv fixes the order of the earlier picks.

    python scripts/paper/spr_active_learning_run.py configs/simulation/spr_simulate_288.yaml \
        --no-cure --n-init 6 --iters 6 --output output/paper/spr_al_run_288

Writes to --output:
    cure/ or nocure/   the spr_simulate.py output (results.csv, per-SVE folders)
    history.csv        per simulated SVE: round (0 = initial), index, inputs, the QoI,
                       and for the acquired ones the GP mean / std before the simulation
    pool.csv           per pool SVE: inputs, final GP mean / std, simulated or not
    active_learning.png  GP mean and std over PC1-PC2, prediction vs simulation, error per round
"""

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import fftjax.utils.precision  # noqa: F401,E402 -- side effect: configures JAX (X64, no GPU prealloc)

from fftjax.learning.surrogates import GPSurrogate  # noqa: E402
from fftjax.utils.config import load_config  # noqa: E402

SIMULATE = Path(__file__).with_name("spr_simulate.py")
UNITS = {"sigma_f": "MPa", "E22": "MPa", "eps_f": "-"}


def farthest_points(Z: np.ndarray, n: int, chosen: list[int]) -> list[int]:
    """n more rows of Z, each the farthest from all chosen so far; the first one of an
    empty set is the row nearest the centroid."""
    chosen = list(chosen)
    if not chosen:
        chosen.append(int(np.argmin(np.linalg.norm(Z - Z.mean(axis=0), axis=1))))
        n -= 1
    dist = np.min(np.linalg.norm(Z[:, None] - Z[None, chosen], axis=2), axis=1)
    for _ in range(n):
        k = int(np.argmax(dist))
        chosen.append(k)
        dist = np.minimum(dist, np.linalg.norm(Z - Z[k], axis=1))
    return chosen


def read_results(path: Path, qoi: str) -> dict[int, float]:
    """index -> QoI of the simulated SVEs with a usable value."""
    if not path.exists():
        return {}
    with path.open() as f:
        return {int(r["index"]): float(r[qoi]) for r in csv.DictReader(f)
                if r.get(qoi) not in (None, "") and np.isfinite(float(r[qoi]))}


def simulate(config: Path, indices: list[int], out: Path, cure: bool, log_level: str | None) -> None:
    """spr_simulate.py on the given SVEs, in its own process (frees the JAX memory per round)."""
    cmd = [sys.executable, str(SIMULATE), str(config), "--indices", *map(str, indices),
           "--output", str(out), "--cure" if cure else "--no-cure"]
    if log_level:
        cmd += ["--log-level", log_level]
    subprocess.run(cmd, check=False)


def write_csv(path: Path, rows: list[dict]) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys, restval="")
        wr.writeheader()
        wr.writerows(rows)


def plot(X: np.ndarray, names: list[str], mean: np.ndarray, std: np.ndarray, history: list[dict],
         qoi: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker  # noqa: F401
    from fftjax.utils.plotting import SEQUENTIAL_CMAP, plasma_colors, save_figure, use_style

    use_style()
    unit = UNITS.get(qoi, "-")
    c0, c1 = plasma_colors(2, stop=0.7)
    idx = np.array([h["index"] for h in history])
    init = np.array([h["round"] == 0 for h in history])
    acq = [h for h in history if h["round"] > 0]

    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2), constrained_layout=True)
    for ax, val, label in ((axes[0], mean, f"GP mean of {qoi} [{unit}]"), (axes[1], std, f"GP std of {qoi} [{unit}]")):
        sc = ax.scatter(X[:, 0], X[:, 1], c=val, s=10, cmap=SEQUENTIAL_CMAP)
        ax.scatter(X[idx[init], 0], X[idx[init], 1], s=45, facecolors="none", edgecolors="k", label="initial")
        ax.scatter(X[idx[~init], 0], X[idx[~init], 1], s=45, marker="s", facecolors="none", edgecolors="k",
                   label="acquired")
        ax.set_xlabel(f"{names[0]} [-]")
        ax.set_ylabel(f"{names[1]} [-]")
        fig.colorbar(sc, ax=ax, label=label)
        ax.legend(loc="best")

    y = np.array([h[qoi] for h in acq])
    m = np.array([h["gp_mean"] for h in acq])
    s = np.array([h["gp_std"] for h in acq])
    ax = axes[2]
    if acq:
        ax.errorbar(y, m, yerr=2.0 * s, fmt="o", color=c0, capsize=3, label="acquired, ±2 std")
        lim = [min(y.min(), (m - 2 * s).min()), max(y.max(), (m + 2 * s).max())]
        ax.plot(lim, lim, color="k", lw=0.8)
        ax.legend(loc="best")
    ax.set_xlabel(f"simulated {qoi} [{unit}]")
    ax.set_ylabel(f"predicted before the simulation [{unit}]")

    ax = axes[3]
    if acq:
        r = np.array([h["round"] for h in acq])
        ax.plot(r, np.abs(m - y), "o-", color=c0, label="|prediction - simulation|")
        ax.plot(r, s, "s--", color=c1, label="GP std (the largest of the pool)")
        ax.legend(loc="best")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_xlabel("round [-]")
    ax.set_ylabel(f"{qoi} [{unit}]")
    save_figure(fig, path, dpi=150)
    plt.close(fig)


def main() -> int:
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    p.add_argument("config", type=Path, help="spr_simulate.py config")
    p.add_argument("--reduced", type=Path, help="reduced.npz (default: next to the config's ensemble)")
    p.add_argument("--dims", type=int, default=2, help="PCA scores used as inputs (default 2)")
    p.add_argument("--no-phi", action="store_true", help="arrangement only: leave phi out of the inputs")
    p.add_argument("--qoi", default="sigma_f", help="results.csv column to learn (default sigma_f)")
    p.add_argument("--n-init", type=int, default=6, help="initial SVEs (default 6)")
    p.add_argument("--iters", type=int, default=6, help="acquisition rounds (default 6)")
    p.add_argument("--batch", type=int, default=1, help="SVEs acquired per round (default 1)")
    p.add_argument("--cure", action=argparse.BooleanOptionalAction, default=None,
                   help="cure residual stresses (default: the config's cure.enabled)")
    p.add_argument("--gp-iters", type=int, default=500)
    p.add_argument("--output", type=Path, required=True, help="output folder of this run")
    p.add_argument("--log-level", help="passed on to spr_simulate.py")
    args = p.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # type: ignore[union-attr] -- in order with the simulations' output

    cfg = load_config(args.config)
    cure = bool(cfg.get("cure", {}).get("enabled", False)) if args.cure is None else args.cure
    red = np.load(args.reduced or Path(cfg["ensemble"]).with_name("reduced.npz"))
    X = red["scores"][:, :args.dims]
    names = [f"PC{i + 1}" for i in range(args.dims)]
    if not args.no_phi:
        X, names = np.column_stack([X, red["phi"]]), names + ["phi"]
    lo, hi = X.min(axis=0), X.max(axis=0)
    Z = (X - lo) / np.where(hi > lo, hi - lo, 1.0)
    args.output.mkdir(parents=True, exist_ok=True)
    results_csv = args.output / ("cure" if cure else "nocure") / "results.csv"
    history_csv = args.output / "history.csv"
    print(f"Pool   : {len(X)} SVEs, inputs {names}, QoI {args.qoi}, cure {'on' if cure else 'off'}  -> {args.output}")

    history: list[dict] = []
    if history_csv.exists():
        with history_csv.open() as f:
            for r in csv.DictReader(f):
                history.append({k: (int(v) if k in ("round", "index") else float(v)) for k, v in r.items() if v != ""})
    failed: set[int] = set()

    def run(indices: list[int], rnd: int, pred: dict[int, tuple[float, float]]) -> None:
        simulate(args.config, indices, args.output, cure, args.log_level)
        y = read_results(results_csv, args.qoi)
        for k in indices:
            if k not in y:
                failed.add(k)
                print(f"  SVE {k}: no {args.qoi} in {results_csv}, left out")
                continue
            row = {"round": rnd, "index": k, **dict(zip(names, X[k])), args.qoi: y[k]}
            if k in pred:
                row.update(gp_mean=pred[k][0], gp_std=pred[k][1])
            history.append(row)
        write_csv(history_csv, history)

    need = args.n_init - sum(h["round"] == 0 for h in history)
    if need > 0:
        have = [h["index"] for h in history]
        new = farthest_points(Z, need, have)[len(have):]
        print(f"Initial: SVEs {new} (farthest-point sampling)")
        run(new, 0, {})

    if len(history) < 2:
        sys.exit(f"{len(history)} SVEs simulated: the GP needs at least 2 (see the spr_simulate.py output above)")

    def fit() -> tuple[np.ndarray, np.ndarray]:
        idx = [h["index"] for h in history]
        gp = GPSurrogate(num_iters=args.gp_iters).fit(X[idx], [h[args.qoi] for h in history],
                                                      x_bounds=(lo, hi), verbose=False)
        mean, var = gp.predict(X)
        return mean, np.sqrt(np.maximum(var, 0.0))

    for rnd in range(max((h["round"] for h in history), default=0) + 1, args.iters + 1):
        mean, std = fit()
        score = std.copy()
        score[[h["index"] for h in history] + sorted(failed)] = -np.inf
        new = [int(k) for k in np.argsort(score)[::-1][:args.batch]]
        print(f"Round {rnd}: {len(history)} simulated, pool std mean {std.mean():.3g} max {score.max():.3g}"
              f"  -> SVE {new}  (predicted {', '.join(f'{mean[k]:.4g} ± {std[k]:.2g}' for k in new)})")
        run(new, rnd, {k: (float(mean[k]), float(std[k])) for k in new})
        for h in history[-len(new):]:
            if h["round"] == rnd:
                print(f"  SVE {h['index']}: {args.qoi} {h[args.qoi]:.4g}  (predicted {h['gp_mean']:.4g} ± {h['gp_std']:.2g})")

    mean, std = fit()
    done = {h["index"] for h in history}
    write_csv(args.output / "pool.csv", [
        {"index": k, **dict(zip(names, X[k])), "gp_mean": mean[k], "gp_std": std[k], "simulated": k in done}
        for k in range(len(X))])
    plot(X, names, mean, std, history, args.qoi, args.output / "active_learning.png")
    print(f"\nPool prediction of {args.qoi}: mean {mean.mean():.4g}, std over the pool {mean.std():.3g}, "
          f"GP std mean {std.mean():.3g}  ({len(history)} SVEs simulated)")
    print(f"-> {history_csv}\n-> {args.output / 'pool.csv'}\n-> {args.output / 'active_learning.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
