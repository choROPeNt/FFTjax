"""
Paired active learning over the micrograph SVEs: every selected SVE is simulated
with and without the cure, and the damage-dependent permeation of both failed
states is evaluated.

The pool is the ensemble of spr_active_learning.py; the inputs of the surrogates
are the first --dims PCA scores of its reduced.npz (the fiber arrangement), with
--clustering the clustering index of its ensemble.npz, and the fiber volume content phi. One job is one SVE in one case (cure | nocure):

    spr_simulate.py    cure (case cure only) and transverse fracture up to failure
    spr_permeation.py  permeation normal to the load on the stored (last) increment,
                       cell mirrored along the flow direction

Jobs run as separate processes, --workers at a time, each bound to one GPU
(CUDA_VISIBLE_DEVICES) taken in turn from --gpus. Two GPUs run the two cases of an
SVE side by side; four GPUs two SVEs per case. No solver changes are needed for
that: the processes are independent.

Loop:
1. --n-init SVEs by farthest-point sampling in the min-max normalized input space,
   and --n-test random SVEs as a test set that never enters the training. In an ensemble
   of overlapping windows a test SVE and a training SVE never share area: the test set
   is drawn from the windows clear of the training ones, and no window touching a test
   SVE is picked afterwards.
2. Exact GPs (learning.GPSurrogate, Matern 5/2, Gaussian noise), one per target.
3. Acquisition: the sum over --acquire of the GP variance divided by the variance
   of the target's training values. --batch SVEs per round, greedily, each pick
   damping the score of its neighbours (factor 1 - exp(-(r / --batch-radius)^2), r
   the distance in the normalized input space), so one round does not spend its
   picks on one spot. With overlapping windows a pick never shares area with an SVE
   already simulated or picked: neighboring windows hold the same fibers twice.
4. Back to 2, --iters rounds. The test set scores every round (metrics.csv), for
   the full inputs and for phi alone.

Targets (per SVE, from both cases):
    sigma_f_cure, sigma_f_nocure   transverse strength [MPa]; none (empty) for a run that reached
                                   the strain ceiling fracture.eps_xx without failing
    dsigma_f                       sigma_f_cure - sigma_f_nocure [MPa]
    eps_f_cure, eps_f_nocure       strain at the peak [-]
    logP_cure, logP_nocure         log10(P_eff / P_m) of the failed state (last
                                   increment: <sigma> below fracture.stop_ratio of
                                   the peak), at the largest direct crack contrast
    dlogP                          logP_cure - logP_nocure, the decades of leakage that
                                   the residual stress adds

Class of the last state (per SVE and case, recorded in history.csv, not regressed):
    class_cure, class_nocure       through  one connected crack crosses the cell normal to the
                                            load (the through path of the permeation solve)
                                   failed   unloaded (stress_left below UNLOADED) without one
                                   intact   neither: the cell still carries load
    stress_left_cure, _nocure      last <sigma_xx> over its peak
A GPClassifier on through / not through gives p_through_<case> per pool SVE (pool.csv)
once both classes occur in at least MIN_LABELS training SVEs.

A rerun continues: jobs whose results exist are not run again, and history.csv
fixes the roles and the order of the earlier picks.

    python scripts/paper/spr_active_learning_paired.py configs/simulation/spr_simulate.yaml \
        --n-init 12 --n-test 40 --iters 12 --batch 4 --output output/paper/spr_al_paired

Writes to --output:
    simulate.yaml, permeation.yaml   the configs of the jobs (fields: last increment only)
    cure/, nocure/                   the spr_simulate.py / spr_permeation.py outputs
    logs/<case>_<index>.log          the output of each job
    history.csv    per SVE: role (init | test | acquired), round, inputs, targets,
                   through-path flags, and for acquired SVEs the GP mean / std of
                   the --acquire targets from before the simulation
    metrics.csv    per round and target: training size, pool std, test R2 / RMSE of
                   the GP on the full inputs and on phi alone
    pool.csv       per pool SVE: inputs, role, final GP mean / std of every target,
                   p_through_<case> of the crack-through classifier
"""

import argparse
import csv
import os
import queue
import subprocess
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# The driver only fits small GPs: keep it off the GPUs, which belong to the jobs.
_JOB_PLATFORM = os.environ.get("JAX_PLATFORMS")
os.environ["JAX_PLATFORMS"] = "cpu"

import numpy as np  # noqa: E402
import yaml  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import fftjax.utils.precision  # noqa: F401,E402 -- side effect: configures JAX (X64)

from fftjax.learning.surrogates import GPClassifier, GPSurrogate  # noqa: E402

HERE = Path(__file__).parent
SIMULATE, PERMEATION = HERE / "spr_simulate.py", HERE / "spr_permeation.py"
CASES = ("cure", "nocure")
TARGETS = ("sigma_f_cure", "sigma_f_nocure", "dsigma_f", "eps_f_cure", "eps_f_nocure",
           "logP_cure", "logP_nocure", "dlogP")
PERM_TAG = "al"
UNLOADED = 0.5     # last stress / peak below this: the cell has failed (any fracture.stop_ratio ends below it)
MIN_LABELS = 8     # labeled training SVEs before the crack-through classifier is fitted


def farthest_points(Z: np.ndarray, n: int, chosen: list[int], allowed: np.ndarray | None = None) -> list[int]:
    """n more rows of Z, each the farthest from all chosen so far; the first one of an
    empty set is the row nearest the centroid. ``allowed``: mask of the rows that may be picked."""
    chosen = list(chosen)
    off = np.zeros(len(Z)) if allowed is None else np.where(allowed, 0.0, np.inf)
    if n <= 0:
        return chosen
    if not chosen:
        chosen.append(int(np.argmin(np.linalg.norm(Z - Z.mean(axis=0), axis=1) + off)))
        n -= 1
    dist = np.min(np.linalg.norm(Z[:, None] - Z[None, chosen], axis=2), axis=1) - off
    for _ in range(n):
        k = int(np.argmax(dist))
        if not np.isfinite(dist[k]):
            break
        chosen.append(k)
        dist = np.minimum(dist, np.linalg.norm(Z - Z[k], axis=1))
    return chosen


def shared_area(ensemble: Path) -> np.ndarray:
    """(N, N) mask: windows i != j that share area (same micrograph, corners closer than one
    edge). All False for an ensemble without window corners (non-overlapping windows)."""
    with np.load(ensemble) as ens:
        n = len(ens["phi"])
        if "origin" not in ens:
            return np.zeros((n, n), bool)
        origin = ens["origin"].astype(int)
        image = np.char.add(np.char.add(ens["sample"], "/"), ens["image"])
    with zipfile.ZipFile(ensemble) as z, z.open("windows.npy") as f:    # the edge, without reading the windows
        version = np.lib.format.read_magic(f)
        header = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        w = header(f)[0][1]
    near = (image[:, None] == image[None]) & (np.abs(origin[:, None] - origin[None]) < w).all(-1)
    return near & ~np.eye(n, dtype=bool)


def write_configs(base: Path, out: Path, pargs: argparse.Namespace) -> tuple[Path, Path]:
    """simulate.yaml and permeation.yaml in ``out``: the base config with output = out, only
    the last fracture increment stored and no cure fields (the permeation reads one state;
    every 10th increment of a few hundred runs would fill the disk), and the permeation block."""
    cfg = yaml.safe_load(base.read_text())
    cfg["output"] = str(out)
    cfg.setdefault("fields", {})["write_every"] = 10 ** 9
    cfg.setdefault("cure", {})["write_fields"] = False
    sim = out / "simulate.yaml"
    sim.write_text(f"# Written by {Path(__file__).name}: {base} with only the last increment stored.\n"
                   + yaml.safe_dump(cfg, sort_keys=False))
    p = cfg.setdefault("permeation", {})
    p.update(d_cr=pargs.d_cr, contrasts=[float(c) for c in pargs.contrasts],
             extrapolate=[1e10], mirror="y", directions="yz")
    p["field_contrast"] = max(p["contrasts"])
    perm = out / "permeation.yaml"
    perm.write_text(f"# Written by {Path(__file__).name}: {sim} with the permeation block of the run.\n"
                    + yaml.safe_dump(cfg, sort_keys=False))
    return sim, perm


def read_fracture(out: Path, case: str) -> dict[int, dict]:
    """index -> results.csv row of the SVEs of one case with a usable sigma_f."""
    path = out / case / "results.csv"
    if not path.exists():
        return {}
    rows = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            try:
                if np.isfinite(float(r["sigma_f"])):
                    rows[int(r["index"])] = r
            except (KeyError, ValueError, TypeError):
                pass   # a cure-only or failed row
    return rows


def read_permeation(out: Path, case: str, k: int) -> dict | None:
    """Failed state of one job: P_eff / P_m normal to the load at the largest direct contrast,
    the intact value and whether the crack is a through path. None if not computed."""
    path = out / case / f"sve_{k:04d}" / f"permeation_{PERM_TAG}.csv"
    if not path.exists():
        return None
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    incs = sorted({int(r["increment"]) for r in rows})
    direct = [r for r in rows if r["method"] in ("direct", "uncracked")]

    def at(inc: int) -> float:
        # Largest direct contrast of this increment: an uncracked increment lists every contrast
        # (also the extrapolation ones, 1e10), a cracked one only those solved directly (1e4).
        rs = [r for r in direct if int(r["increment"]) == inc]
        return float(max(rs, key=lambda r: float(r["contrast"]))["P_yy"])

    last = [r for r in rows if int(r["increment"]) == incs[-1]]
    return {"P": at(incs[-1]), "P0": at(incs[0]),
            "through": any("y" in r["connected"] and r["method"] == "extrapolated" for r in last),
            "converged": all(r["converged"] == "True" for r in last)}


def stress_left(out: Path, case: str, k: int) -> float:
    """Last <sigma_xx> of the load curve over its peak; nan without a curve."""
    path = out / case / f"sve_{k:04d}" / "fracture_curve.csv"
    if not path.exists():
        return float("nan")
    sig = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True)["sigma_xx"])
    return float(sig[-1] / sig.max()) if sig.size and sig.max() > 0.0 else float("nan")


def crack_class(through: bool, left: float) -> str:
    """through | failed | intact (see the module docstring); "" if the stress is unknown."""
    if through:
        return "through"
    if not np.isfinite(left):
        return ""
    return "failed" if left < UNLOADED else "intact"


class Pool:
    """Runs jobs (case, index) as processes, each on the next free GPU."""

    def __init__(self, sim: Path, perm: Path, out: Path, gpus: list[str], workers: int, log_level: str | None,
                 fracture_precision: str = "float64", permeation: bool = True):
        self.sim, self.perm, self.out, self.log_level = sim, perm, out, log_level
        self.permeation = permeation
        self.single = fracture_precision == "float32"
        self.workers = workers
        self.slots: queue.Queue = queue.Queue()
        for i in range(workers):
            self.slots.put(gpus[i % len(gpus)] if gpus else None)
        self.lock = threading.Lock()
        (out / "logs").mkdir(parents=True, exist_ok=True)

    def _job(self, case: str, k: int) -> None:
        gpu = self.slots.get()
        env = dict(os.environ)
        if _JOB_PLATFORM is None:
            env.pop("JAX_PLATFORMS", None)
        else:
            env["JAX_PLATFORMS"] = _JOB_PLATFORM
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = gpu
        flag = ["--cure"] if case == "cure" else []
        cmds: list[tuple[list[str], dict]] = []           # command, environment on top of env
        if k not in read_fracture(self.out, case):
            sim = [sys.executable, "-u", str(SIMULATE), str(self.sim), "--indices", str(k),
                   "--output", str(self.out), "--cure" if case == "cure" else "--no-cure",
                   *(["--log-level", self.log_level] if self.log_level else [])]
            if not self.single:
                cmds.append((sim, {}))
            else:
                # float32 fracture; the cure before it in float64 (it does not converge in float32),
                # handed over as sve_<index>/cure_state.npz.
                if case == "cure" and not (self.out / case / f"sve_{k:04d}" / "cure_state.npz").exists():
                    cmds.append((sim + ["--cure-only", "--overwrite"], {"JAX_ENABLE_X64": "1"}))
                cmds.append((sim + (["--reuse-cure"] if case == "cure" else []), {"JAX_ENABLE_X64": "0"}))
        if self.permeation and read_permeation(self.out, case, k) is None:
            cmds.append(([sys.executable, "-u", str(PERMEATION), str(self.perm), *flag, "--indices", str(k),
                          "--every", str(10 ** 9), "--every-post", str(10 ** 9), "--tag", PERM_TAG], {}))
        t0 = time.perf_counter()
        try:
            with (self.out / "logs" / f"{case}_{k:04d}.log").open("a") as log:
                for cmd, extra in cmds:
                    rc = subprocess.run(cmd, env=env | extra, stdout=log, stderr=subprocess.STDOUT,
                                        check=False).returncode
                    # spr_simulate.py returns 1 for a not converged increment but still writes its
                    # row: go on to the permeation only if the fracture result is there.
                    if rc != 0 and k not in read_fracture(self.out, case):
                        break
        finally:
            self.slots.put(gpu)
        with self.lock:
            ok = k in read_fracture(self.out, case)
            print(f"    {case:6s} SVE {k:4d}  {'done' if ok else 'FAILED'}  "
                  f"{time.perf_counter() - t0:5.0f} s  (GPU {gpu if gpu is not None else '-'})", flush=True)

    def run(self, indices: list[int]) -> None:
        jobs = [(c, k) for k in indices for c in CASES]
        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            list(ex.map(lambda j: self._job(*j), jobs))


def targets_of(out: Path, k: int, frac: dict[str, dict[int, dict]]) -> dict | None:
    """The targets of one SVE, None unless both cases have a fracture result."""
    if any(k not in frac[c] for c in CASES):
        return None
    row: dict = {}
    for c in CASES:
        r = frac[c][k]
        # Failed: the load curve has a peak before its end, or the run ended in an unstable
        # crack. Otherwise the strain ceiling fracture.eps_xx was reached first: the last
        # value is no strength and the state is not a failed one, so no targets.
        failed = r.get("peak_interior") == "True" or r.get("fracture_unstable") == "True"
        row[f"failed_{c}"] = int(failed)
        row[f"E22_{c}"] = float(r["E22"])
        row[f"fracture_converged_{c}"] = r.get("fracture_converged", "")
        row[f"sigma_f_{c}"] = float(r["sigma_f"]) if failed else float("nan")
        row[f"eps_f_{c}"] = float(r["eps_f"]) if failed else float("nan")
        pm = read_permeation(out, c, k)
        if pm is not None and pm["P"] > 0.0:
            row[f"logP_{c}"] = float(np.log10(pm["P"])) if failed else float("nan")
            row[f"P0_{c}"] = pm["P0"]
            row[f"through_{c}"] = int(pm["through"])
            row[f"stress_left_{c}"] = stress_left(out, c, k)
            row[f"class_{c}"] = crack_class(pm["through"], row[f"stress_left_{c}"])
    row["dsigma_f"] = row["sigma_f_cure"] - row["sigma_f_nocure"]
    nan = float("nan")
    row["dlogP"] = row.get("logP_cure", nan) - row.get("logP_nocure", nan)
    return row


def make_kernel(kind: str, d: int, i_phi: int):
    """Kernel over d inputs, phi at column i_phi. ``matern``: one Matern-5/2 with a single
    length (None, the GPSurrogate default). ``composite``: a linear trend in phi plus a
    Matern-5/2 with one length per input (ARD), so the strength's rise with the fiber fraction
    is the global part and the fiber arrangement the local correction around it."""
    if kind == "matern":
        return None
    import gpjax as gpx
    import jax.numpy as jnp
    return (gpx.kernels.Linear(active_dims=[i_phi])
            + gpx.kernels.Matern52(active_dims=list(range(d)), lengthscale=jnp.ones(d)))


def fit_predict(X, lo, hi, idx: list[int], y: np.ndarray, Xq, iters: int, kernel: str = "matern",
                i_phi: int = -1):
    """GP on the rows ``idx`` with a finite target -> (mean, std, std_obs) at Xq, None below 3
    points. std is that of the latent function (what the acquisition reduces), std_obs adds
    the fitted noise: the error to expect of a prediction against a simulated SVE."""
    ok = np.isfinite(y)
    if ok.sum() < 3 or np.ptp(y[ok]) == 0.0:
        return None
    rows = np.asarray(idx)[ok]
    d = X.shape[1]
    gp = GPSurrogate(kernel=make_kernel(kernel, d, i_phi % d), num_iters=iters)
    gp.fit(X[rows], y[ok], x_bounds=(lo, hi), verbose=False)
    mean, var = gp.predict(Xq)
    var = np.maximum(var, 0.0)
    return mean, np.sqrt(var), np.sqrt(var + gp.noise_std ** 2)


def fit_through(X, lo, hi, train: list[dict], case: str, Xq) -> np.ndarray | None:
    """p(through crack) at Xq from a GPClassifier on the labeled training SVEs of one case;
    None below MIN_LABELS labels or with one class only."""
    lab = [(h["index"], h[f"class_{case}"] == "through") for h in train if h.get(f"class_{case}")]
    y = np.array([t for _, t in lab])
    if len(lab) < MIN_LABELS or y.all() or not y.any():
        return None
    gp = GPClassifier().fit(X[[k for k, _ in lab]], y, x_bounds=(lo, hi))
    return gp.predict(Xq)


def r2_rmse(y: np.ndarray, m: np.ndarray) -> tuple[float, float]:
    ok = np.isfinite(y) & np.isfinite(m)
    if ok.sum() < 2:
        return float("nan"), float("nan")
    res = float(np.sum((y[ok] - m[ok]) ** 2))
    tot = float(np.sum((y[ok] - y[ok].mean()) ** 2))
    return (1.0 - res / tot if tot > 0 else float("nan")), float(np.sqrt(res / ok.sum()))


def write_csv(path: Path, rows: list[dict]) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys, restval="")
        wr.writeheader()
        wr.writerows(rows)
    tmp.replace(path)


def detect_gpus() -> list[str]:
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if vis.strip():
        return [g for g in vis.split(",") if g.strip()]
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                             capture_output=True, text=True, check=True).stdout
        return [g.strip() for g in out.splitlines() if g.strip()]
    except (OSError, subprocess.CalledProcessError):
        return []


def main() -> int:
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    p.add_argument("config", type=Path, help="spr_simulate.py config (the paper setup)")
    p.add_argument("--output", type=Path, required=True, help="output folder of this run")
    p.add_argument("--reduced", type=Path, help="reduced.npz (default: next to the config's ensemble)")
    p.add_argument("--dims", type=int, default=2, help="PCA scores used as inputs, plus phi (default 2)")
    p.add_argument("--clustering", choices=("none", "total", "directional"), default="none",
                   help="clustering index as further input: total (C), or directional (its parts from bands "
                        "normal to the load and along it); default none")
    p.add_argument("--n-init", type=int, default=12, help="initial SVEs, farthest-point sampling (default 12)")
    p.add_argument("--n-test", type=int, default=40, help="random test SVEs, never trained on (default 40)")
    p.add_argument("--iters", type=int, default=12, help="acquisition rounds (default 12)")
    p.add_argument("--batch", type=int, default=4, help="SVEs acquired per round (default 4)")
    p.add_argument("--batch-radius", type=float, default=0.15,
                   help="length in the normalized input space over which a pick damps the score "
                        "of its neighbours within a round (default 0.15)")
    p.add_argument("--acquire", nargs="+", default=["sigma_f_cure", "logP_cure"], choices=TARGETS,
                   help="targets whose scaled GP variances are summed (default sigma_f_cure logP_cure)")
    p.add_argument("--seed", type=int, default=0, help="seed of the test set (default 0)")
    p.add_argument("--gpus", help="comma-separated GPU ids for the jobs (default: CUDA_VISIBLE_DEVICES, "
                                  "else nvidia-smi, else none)")
    p.add_argument("--workers", type=int, help="jobs at a time (default: one per GPU, 1 without GPUs)")
    p.add_argument("--d-cr", type=float, default=0.5, help="crack threshold of the permeation (default 0.5)")
    p.add_argument("--contrasts", type=float, nargs="+", default=[1e1, 1e2, 1e3, 1e4],
                   help="direct crack contrasts, ascending; the target uses the largest (default 1e1 .. 1e4)")
    p.add_argument("--gp-iters", type=int, default=500)
    p.add_argument("--kernel", choices=("matern", "composite"), default="matern",
                   help="matern: one Matern-5/2 (default); composite: linear in phi + Matern-5/2 "
                        "with a length per input")
    p.add_argument("--log-level", default="run", help="passed on to spr_simulate.py (default run)")
    p.add_argument("--fracture-precision", choices=("float64", "float32"), default="float64",
                   help="float32: fracture in single precision (about 3 times faster on the GPU); the cure "
                        "before it and the permeation stay in float64 (default float64)")
    p.add_argument("--permeation", action=argparse.BooleanOptionalAction, default=True,
                   help="--no-permeation: cure and fracture only, no logP targets and no crack class for the "
                        "new SVEs (take logP out of --acquire); a later run without it adds the permeation "
                        "of every SVE that lacks it")
    args = p.parse_args()
    if not args.permeation and any("logP" in t for t in args.acquire):
        p.error("--no-permeation: --acquire must not hold a logP target")
    sys.stdout.reconfigure(line_buffering=True)  # type: ignore[union-attr]

    cfg = yaml.safe_load(args.config.read_text())
    red = np.load(args.reduced or Path(cfg["ensemble"]).with_name("reduced.npz"))
    extra: dict[str, np.ndarray] = {}
    if args.clustering != "none":
        with np.load(cfg["ensemble"]) as ens:
            if "clustering" not in ens:
                sys.exit(f"{cfg['ensemble']} has no clustering index: rebuild it with spr_active_learning.py")
            c = ens["clustering"]                    # (N, 3): all waves, bands normal to the load, along it
        extra = {"C": c[:, 0]} if args.clustering == "total" else {"C_normal": c[:, 1], "C_along": c[:, 2]}
    names = [f"PC{i + 1}" for i in range(args.dims)] + list(extra) + ["phi"]
    X = np.column_stack([red["scores"][:, :args.dims], *extra.values(), red["phi"]])
    lo, hi = X.min(axis=0), X.max(axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)
    Z = (X - lo) / span
    i_phi = len(names) - 1

    near = shared_area(Path(cfg["ensemble"]))

    def touching(role_is) -> np.ndarray:
        """Mask of the windows that share area with a window whose role passes ``role_is``."""
        ks = [k for k, (r, _) in roles.items() if role_is(r)]
        return near[ks].any(axis=0) if ks else np.zeros(len(X), bool)

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    sim, perm = write_configs(args.config, out, args)
    gpus = args.gpus.split(",") if args.gpus else detect_gpus()
    workers = args.workers or max(1, len(gpus))
    pool = Pool(sim, perm, out, gpus, workers, args.log_level, args.fracture_precision, args.permeation)
    print(f"Pool   : {len(X)} SVEs, inputs {names}, kernel {args.kernel}  -> {out}")
    print(f"Jobs   : {workers} at a time on GPUs {gpus or '- (none found)'}; cases {CASES}")
    print(f"Targets: {', '.join(TARGETS)}; acquisition on {args.acquire}")

    # ---- roles: history.csv fixes the earlier ones -------------------------------------------
    history_csv, metrics_csv = out / "history.csv", out / "metrics.csv"
    roles: dict[int, tuple[str, int]] = {}          # index -> (role, round)
    preds: dict[int, dict] = {}                      # index -> gp_mean_*/gp_std_* before the simulation
    if history_csv.exists():
        with history_csv.open() as f:
            for r in csv.DictReader(f):
                k = int(r["index"])
                roles[k] = (r["role"], int(r["round"]))
                preds[k] = {c: float(v) for c, v in r.items() if c.startswith("gp_") and v != ""}
    metrics: list[dict] = []
    if metrics_csv.exists():
        with metrics_csv.open() as f:
            metrics = list(csv.DictReader(f))
    failed: set[int] = set()

    def history() -> list[dict]:
        frac = {c: read_fracture(out, c) for c in CASES}
        rows = []
        for k, (role, rnd) in roles.items():
            t = targets_of(out, k, frac)
            if t is None:
                failed.add(k)
                continue
            failed.discard(k)
            rows.append({"role": role, "round": rnd, "index": k, **dict(zip(names, X[k])), **t, **preds.get(k, {})})
        write_csv(history_csv, rows)
        return rows

    def simulate(indices: list[int], role: str, rnd: int) -> None:
        for k in indices:
            roles[k] = (role, rnd)
        print(f"  {role} round {rnd}: SVEs {indices}")
        pool.run(indices)
        for h in history():
            if h["index"] in indices and not (h["failed_cure"] and h["failed_nocure"]):
                print(f"    SVE {h['index']}: not failed at the strain ceiling fracture.eps_xx in "
                      f"{' and '.join(c for c in CASES if not h[f'failed_{c}'])}: no strength, raise eps_xx")
        for k in indices:
            if k in failed:
                print(f"    SVE {k}: a case without result, left out (see logs/)")

    # Unfinished jobs of an earlier run first (the roles are already in history.csv).
    if roles:
        pool.run(sorted(roles))
        history()

    n_have = sum(r == "init" for r, _ in roles.values())
    if n_have < args.n_init:
        have = [k for k, (r, _) in roles.items() if r != "test"]
        new = farthest_points(Z, args.n_init - n_have, have, ~touching(lambda r: r == "test"))[len(have):]
        simulate([k for k in new if k not in roles], "init", 0)
    n_have = sum(r == "test" for r, _ in roles.values())
    if n_have < args.n_test:
        rng = np.random.default_rng(args.seed)
        taken = touching(lambda r: r != "test")
        free = [k for k in rng.permutation(len(X)) if int(k) not in roles and not taken[k]]
        if near.any():
            print(f"  test set: {int(taken.sum())} windows share area with a training SVE and are left out")
        simulate([int(k) for k in free[:args.n_test - n_have]], "test", -1)

    # ---- surrogates ---------------------------------------------------------------------------
    def fit_all(hist: list[dict]):
        """Per target: GP on the training SVEs, at the whole pool, full inputs and phi alone."""
        train = [h for h in hist if h["role"] != "test"]
        idx = [h["index"] for h in train]
        full, phi = {}, {}
        for t in TARGETS:
            y = np.array([h.get(t, np.nan) for h in train], dtype=float)
            full[t] = fit_predict(X, lo, hi, idx, y, X, args.gp_iters, args.kernel, i_phi)
            phi[t] = fit_predict(X[:, [i_phi]], lo[[i_phi]], hi[[i_phi]], idx, y, X[:, [i_phi]],
                                 args.gp_iters, args.kernel, 0)
        return train, full, phi

    def score_round(rnd: int, hist: list[dict], train, full, phi) -> None:
        test = [h for h in hist if h["role"] == "test"]
        ti = [h["index"] for h in test]
        for t in TARGETS:
            if full[t] is None:
                continue
            y_train = np.array([h.get(t, np.nan) for h in train], dtype=float)
            y_test = np.array([h.get(t, np.nan) for h in test], dtype=float)
            row = {"round": rnd, "target": t, "n_train": int(np.isfinite(y_train).sum()),
                   "n_test": int(np.isfinite(y_test).sum()), "train_std": float(np.nanstd(y_train)),
                   "pool_std_mean": float(full[t][1].mean()), "pool_std_max": float(full[t][1].max())}
            if ti:
                row["r2"], row["rmse"] = r2_rmse(y_test, full[t][0][ti])
                if phi[t] is not None:
                    row["r2_phi"], row["rmse_phi"] = r2_rmse(y_test, phi[t][0][ti])
            metrics[:] = [m for m in metrics if not (int(m["round"]) == rnd and m["target"] == t)] + [row]
        write_csv(metrics_csv, metrics)
        def num(m: dict, key: str) -> float:
            return float(m[key]) if m.get(key) not in (None, "") else float("nan")

        line = "  ".join(f"{m['target']} R2 {num(m, 'r2'):.2f} (phi {num(m, 'r2_phi'):.2f})"
                         for m in metrics if int(m["round"]) == rnd and m["target"] in args.acquire)
        print(f"  test   : {line}")

    def acquisition(train, full) -> np.ndarray:
        score = np.zeros(len(X))
        for t in args.acquire:
            if full[t] is None:
                continue
            var_y = float(np.nanvar([h.get(t, np.nan) for h in train]))
            score += full[t][1] ** 2 / (var_y if var_y > 0 else 1.0)
        return score

    hist = history()
    if sum(h["role"] != "test" for h in hist) < 3:
        sys.exit(f"{len(hist)} usable SVEs: the GPs need at least 3 training SVEs (see {out / 'logs'})")

    first = max((rnd for role, rnd in roles.values() if role == "acquired"), default=0) + 1
    for rnd in range(first, args.iters + 1):
        train, full, phi = fit_all(hist)
        score_round(rnd - 1, hist, train, full, phi)
        score = acquisition(train, full)
        score[sorted(set(roles) | failed)] = -np.inf
        score[touching(lambda r: True)] = -np.inf     # no area twice: not of a test SVE, not of a trained one
        new: list[int] = []
        s = score.copy()
        for _ in range(args.batch):
            k = int(np.argmax(s))
            if not np.isfinite(s[k]):
                break
            new.append(k)
            r = np.linalg.norm(Z - Z[k], axis=1)
            s = np.where(np.isfinite(s), s * (1.0 - np.exp(-(r / args.batch_radius) ** 2)), s)
            s[k] = -np.inf
            s[near[k]] = -np.inf                       # nor of an earlier pick of this round
        if not new:
            print(f"Round {rnd}: the pool is used up")
            break
        for k in new:
            preds[k] = {}
            for t in args.acquire:
                if full[t] is not None:
                    preds[k][f"gp_mean_{t}"] = float(full[t][0][k])
                    preds[k][f"gp_std_{t}"] = float(full[t][2][k])     # with the noise
        print(f"Round {rnd}: {len(train)} trained on, acquisition max {np.max(score[np.isfinite(score)]):.3g}")
        simulate(new, "acquired", rnd)
        hist = history()
        for h in hist:
            if h["index"] in new:
                print("    SVE {:4d}: ".format(h["index"]) + "  ".join(
                    f"{t} {h.get(t, float('nan')):.4g} (predicted {h.get(f'gp_mean_{t}', float('nan')):.4g} "
                    f"± {h.get(f'gp_std_{t}', float('nan')):.2g})" for t in args.acquire))

    train, full, phi = fit_all(hist)
    last = max((rnd for role, rnd in roles.values() if role == "acquired"), default=0)
    score_round(last, hist, train, full, phi)
    p_through = {c: fit_through(X, lo, hi, train, c, X) for c in CASES}
    for c in CASES:
        lab = [h[f"class_{c}"] for h in train if h.get(f"class_{c}")]
        print(f"  class  : {c}: " + ", ".join(f"{lab.count(n)} {n}" for n in ("through", "failed", "intact"))
              + ("" if p_through[c] is None else f"; p(through) over the pool {p_through[c].min():.2f} to "
                 f"{p_through[c].max():.2f}, mean {p_through[c].mean():.2f}"))
    rows = []
    for k in range(len(X)):
        row = {"index": k, **dict(zip(names, X[k])), "role": roles.get(k, ("", 0))[0]}
        for t in TARGETS:
            if full[t] is not None:
                row[f"{t}_mean"], row[f"{t}_std"] = float(full[t][0][k]), float(full[t][1][k])
                row[f"{t}_std_obs"] = float(full[t][2][k])
        for c in CASES:
            if p_through[c] is not None:
                row[f"p_through_{c}"] = float(p_through[c][k])
        rows.append(row)
    write_csv(out / "pool.csv", rows)
    n = {r: sum(h["role"] == r for h in hist) for r in ("init", "acquired", "test")}
    print(f"\n{n['init']} initial + {n['acquired']} acquired + {n['test']} test SVEs, {len(failed)} left out")
    print(f"-> {history_csv}\n-> {metrics_csv}\n-> {out / 'pool.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
