"""
Structure-property active learning on micrograph SVEs, step by step.

Stage ``size``: the SVE edge from the error of the fiber volume content
(Kanit et al. 2003). For n_sim simulated SVEs per sample (--n-sim) the mean
FVC has the relative error e_rel(L) = 2 s_phi(L) / (phi_mean sqrt(n_sim)), with
s_phi the spread of phi over the windows of edge L; --sve-edge auto takes the
smallest L at which every sample meets --e-rel and still has n_sim windows.
n_sim is fixed on purpose: over the windows of a fixed set of micrographs
e_rel grows with L (fewer windows faster than s_phi falls), so the error of
the whole pool would always pick the smallest window.

Stage ``describe``: each sample folder (one fiber volume
content, e.g. data/microscopy/RTM_2-2_50) is one ensemble. Every segmented
micrograph is coarsened to --px-per-d pixels per fiber diameter d and cut into
SVE windows of edge --sve-edge d (non-overlapping; --overlap 0.5 shares half an edge
between neighbors, --rotate turns the micrographs by 90 degrees so that x, the load
direction, is the image's horizontal). Per window: fiber fraction
phi, cluster count, and the non-periodic two-point correlation S2 and cluster
function C2 (descriptors), radially averaged to r <= edge / 2, and the
normalized autocovariance chi = (S2 - phi^2) / (phi - phi^2), which takes out
the window-to-window phi scatter (chi(0) = 1, chi -> 0 beyond correlation). The ensembles
are summarized in a table, a figure and the CSV behind it.

Stage ``reduce``: PCA (descriptors.pca) of the pooled SVE feature matrix, by
default the autocovariance curves chi (--features chi: the arrangement without
phi; raw S2 is ~99 % phi in PC1), or S2 / S2+C2. Same units throughout, so no
standardization.

Stage ``density``: Gaussian mixtures (full covariance, EM, BIC-chosen number of
components up to --gmm-max) on the first --gmm-dims PC scores, one per sample
(FVC) and one pooled over all SVEs (the population density for the selection).

Planned next stage: ``select`` (initial training SVEs spread over the reduced space).

    python scripts/paper/spr_active_learning.py                       # data/microscopy/*, edge from --e-rel
    python scripts/paper/spr_active_learning.py --n-sim 100 --e-rel 0.025
    python scripts/paper/spr_active_learning.py --sve-edge 10 --px-per-d 24
    python scripts/paper/spr_active_learning.py --sve-edge 12 --px-per-d 48 --coarsen 5/2   # 576 px windows

Writes to --out (default output/paper/spr_active_learning/):
    window_size.csv       per sample and edge [d, um of the pixels cut]: windows, phi mean / std, e_rel
    window_size.png       e_rel over the edge per sample, the target and the chosen edge
    ensemble.npz          windows (N, w, w) uint8, labels (N, w, w) uint16 (fiber instances,
                          1..k per window), sample, image, phi, n_clusters,
                          r [d], S2, C2, chi = (S2 - phi^2) / (phi - phi^2) (N, nr),
                          settings -- the input of later stages
    ensemble_summary.csv  per sample: windows, phi mean/std, clusters, C2/S2 at r = d
    ensemble_curves.csv   r and mean / 5 % / 95 % of S2, chi, C2 per sample (the figure data)
    ensemble.png          S2, chi, C2, local phi and one SVE per sample
    reduced.npz           features, scores (N, k), components (k, F), mean, explained ratio, sample
    reduction_scores.csv  sample, image, phi and the first k scores per SVE
    reduction.png         scree, loadings over r, PC1-PC2 and PC1-phi scatter
    gmm.json              per sample and pooled: weights, means, covariances, BIC over k
    gmm.png               PC1-PC2 with per-FVC mixture contours, pooled density, BIC
"""

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64, no GPU prealloc)

import argparse
import csv
import json
import sys
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy import ndimage
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from fftjax.descriptors import pca, radial_average, two_point_cluster_function, two_point_correlation  # noqa: E402
from fftjax.descriptors.correlation import cluster_labels  # noqa: E402
from fftjax.generation.instances import coarsen_labels, relabel  # noqa: E402
from fftjax.utils.io.reader import read_segmentation  # noqa: E402


def segmentation_grid(path: Path, px_per_d: float, coarsen: Fraction | None = None) -> tuple[np.ndarray, float]:
    """Instance labels coarsened to px_per_d pixels per fiber diameter (fiber = labels > 0),
    and that diameter in px. ``coarsen`` p/q fixes the factor: every pixel repeated q times,
    then the majority vote over p x p blocks (an area-weighted vote, no interpolation)."""
    labels = read_segmentation(path)
    _, area = np.unique(labels[labels > 0], return_counts=True)
    d_px = 2.0 * np.sqrt(np.median(area) / np.pi)
    if coarsen is None:
        return coarsen_labels(labels, max(1, int(round(d_px / px_per_d)))), float(d_px)
    p, q = coarsen.numerator, coarsen.denominator
    if q > 1:
        labels = np.repeat(np.repeat(labels, q, axis=0), q, axis=1)
    return coarsen_labels(labels, p), float(d_px)


def window_origins(shape: tuple[int, int], w: int, stride: int | None = None) -> list[tuple[int, int]]:
    """Corners of the w x w windows, row by row; ``stride`` < w makes them overlap (default w)."""
    s = stride or w
    return [(i, j) for i in range(0, shape[0] - w + 1, s) for j in range(0, shape[1] - w + 1, s)]


def cut_windows(g: np.ndarray, w: int, stride: int | None = None) -> list[np.ndarray]:
    """w x w windows, row by row; non-overlapping unless ``stride`` < w."""
    return [g[i:i + w, j:j + w] for i, j in window_origins(g.shape, w, stride)]


_Q = np.stack(np.meshgrid(np.arange(-6, 7), np.arange(-6, 7), indexing="ij"), -1).reshape(-1, 2)
_Q = _Q[np.any(_Q != 0, 1)]


def clustering_index(labels: np.ndarray, length: float = 0.1) -> tuple[float, float, float]:
    """Relative spread of the fiber content smoothed over ``length`` (cell units), from the fiber
    centers x_j and areas A_j: C = sqrt(sum_q |rho_q|^2 exp(-4 pi^2 length^2 |q|^2)) / sum_j A_j,
    rho_q = sum_j A_j exp(-2 pi i q.x_j), q != 0. Returned: C, and its parts from waves along
    axis 0 (bands normal to the load) and along axis 1 (bands along the load)."""
    idx = np.unique(labels[labels > 0])
    if idx.size == 0:
        return 0.0, 0.0, 0.0
    A = ndimage.sum_labels(np.ones(labels.shape), labels, idx)
    x = np.array(ndimage.center_of_mass(labels > 0, labels, idx)) / labels.shape[0]
    p = (np.abs((A[:, None] * np.exp(-2j * np.pi * x @ _Q.T)).sum(0)) ** 2
         * np.exp(-4 * np.pi ** 2 * length ** 2 * (_Q ** 2).sum(1)))
    return tuple(float(np.sqrt(p[m].sum()) / A.sum()) for m in (slice(None), _Q[:, 1] == 0, _Q[:, 0] == 0))


Grids = dict[str, list[tuple[str, np.ndarray, float]]]   # sample -> [(image, labels, d_px)]


def load_grids(samples: list[str], px_per_d: float, coarsen: Fraction | None = None, rotate: bool = False) -> Grids:
    """Every micrograph (.h5 or .labels.tif) of every sample as a coarsened grid, read once for all stages.
    ``rotate`` turns each by 90 degrees: axis 0 (x, the load direction) is then the image's horizontal."""
    turn = np.rot90 if rotate else (lambda g: g)
    grids: Grids = {}
    for sample in map(Path, samples):
        files = sorted(sample.rglob("*.h5")) or sorted(sample.rglob("*.labels.tif"))
        print(f"{sample.name}: {len(files)} images", flush=True)
        grids[sample.name] = [(f.name.removesuffix(f.suffix).removesuffix(".labels"),
                               *(lambda g, d: (np.ascontiguousarray(turn(g)), d))(*segmentation_grid(f, px_per_d, coarsen)))
                              for f in files]
    return grids


def window_size_study(grids: Grids, px_per_d: float, edges: np.ndarray, n_sim: int) -> list[dict]:
    """Per sample and edge [d]: windows, phi mean / spread over them, and e_rel for n_sim SVEs."""
    rows = []
    for name, images in grids.items():
        for edge in edges:
            w = int(round(edge * px_per_d))
            phi = np.array([(win > 0).mean() for _, g, _ in images for win in cut_windows(g, w)])
            if phi.size < 2:
                continue
            mean, std = float(phi.mean()), float(phi.std(ddof=1))
            rows.append({"sample": name, "edge_d": float(edge), "windows": int(phi.size),
                         "phi_mean": mean, "phi_std": std, "e_rel": 2.0 * std / (mean * np.sqrt(n_sim))})
    return rows


def choose_edge(rows: list[dict], target: float, n_sim: int) -> float | None:
    """Smallest edge at which every sample meets the target with at least n_sim windows."""
    names = {r["sample"] for r in rows}
    for edge in sorted({r["edge_d"] for r in rows}):
        ok = {r["sample"] for r in rows
              if r["edge_d"] == edge and r["e_rel"] <= target and r["windows"] >= n_sim}
        if ok == names:
            return edge
    return None


def plot_window_size(rows: list[dict], target: float, edge: float | None, n_sim: int,
                     edge_um, path: Path) -> None:
    import matplotlib.pyplot as plt

    from fftjax.utils.plotting import plasma_colors, save_figure, use_style

    use_style()
    names = list(dict.fromkeys(r["sample"] for r in rows))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for c, name in zip(plasma_colors(len(names)), names):
        rs = [r for r in rows if r["sample"] == name]
        ax.plot([r["edge_d"] for r in rs], [100 * r["e_rel"] for r in rs], color=c, label=nominal(name))
    ax.axhline(100 * target, color="k", lw=0.8, ls="--", label=f"target {100 * target:g} %")
    if edge is not None:
        size = f"{edge:g} d" + (f" = {edge_um(edge):.1f} um" if edge_um else "")
        ax.axvline(edge, color="k", lw=0.8, ls=":", label=f"chosen edge {size}")
    ax.set_xlabel("SVE edge [d]")
    ax.set_ylabel("relative error of the mean FVC e_rel [%]")
    ax.set_title(f"Window size for n_sim = {n_sim} SVEs per sample")
    ax.legend()
    save_figure(fig, path, dpi=150)


def describe_window(win: np.ndarray, r_grid: np.ndarray, px_per_d: float) -> dict:
    """phi, clusters and radial S2 / C2 (non-periodic) of one SVE on r_grid [d]."""
    g = win[..., None]
    n = g.shape
    L = (n[0] / px_per_d, n[1] / px_per_d, 1.0)                     # lengths in d
    r, s2 = radial_average(two_point_correlation(g, n, periodic=False), L)
    _, c2 = radial_average(two_point_cluster_function(g, n, periodic=False), L)
    return {
        "phi": float(win.mean()), "n_clusters": cluster_labels(win == 1, periodic=False)[1],
        "S2": np.interp(r_grid, r, s2), "C2": np.interp(r_grid, r, c2),
    }


def build_ensemble(grids: Grids, px_per_d: float, edge_d: float, r_grid: np.ndarray, overlap: float = 0.0) -> dict:
    """All SVEs of all samples with their descriptors, stacked. ``overlap``: shared fraction of the
    edge between neighboring windows (0.5: every second window is one of the non-overlapping set)."""
    rec = {k: [] for k in ("windows", "labels", "sample", "image", "origin", "clustering", "phi", "n_clusters", "S2", "C2")}
    w = int(round(edge_d * px_per_d))
    stride = max(1, int(round(w * (1.0 - overlap))))
    for name, images in grids.items():
        for image, g, _ in images:
            print(f"  {name} {image}: {len(window_origins(g.shape, w, stride))} windows", flush=True)
            for i, j in window_origins(g.shape, w, stride):
                lab = relabel(g[i:i + w, j:j + w])
                win = (lab > 0).astype(np.uint8)
                desc = describe_window(win, r_grid, px_per_d)
                rec["windows"].append(win)
                rec["labels"].append(lab)
                rec["origin"].append((i, j))
                rec["clustering"].append(clustering_index(lab))
                rec["sample"].append(name)
                rec["image"].append(image)
                for k in ("phi", "n_clusters", "S2", "C2"):
                    rec[k].append(desc[k])
    ens = {k: np.asarray(v) for k, v in rec.items()}
    phi = ens["phi"][:, None]
    ens["chi"] = (ens["S2"] - phi ** 2) / np.maximum(phi - phi ** 2, 1e-12)   # normalized autocovariance
    return ens


def summarize(ens: dict, r_grid: np.ndarray) -> list[dict]:
    rows = []
    i_d = int(np.argmin(np.abs(r_grid - 1.0)))
    for name in dict.fromkeys(ens["sample"]):
        m = ens["sample"] == name
        rows.append({
            "sample": name, "windows": int(m.sum()), "images": len(set(ens["image"][m])),
            "phi_mean": float(ens["phi"][m].mean()), "phi_std": float(ens["phi"][m].std(ddof=1)),
            "clusters_mean": float(ens["n_clusters"][m].mean()),
            "C2_over_S2_at_d": float(ens["C2"][m, i_d].mean() / ens["S2"][m, i_d].mean()),
        })
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def curve_rows(ens: dict, r_grid: np.ndarray) -> list[dict]:
    """r and mean / 5 % / 95 % of S2, chi and C2 per sample, long format."""
    rows = []
    for name in dict.fromkeys(ens["sample"]):
        m = ens["sample"] == name
        for key in ("S2", "chi", "C2"):
            mean = ens[key][m].mean(axis=0)
            lo, hi = np.percentile(ens[key][m], [5, 95], axis=0)
            rows += [{"sample": name, "descriptor": key, "r_d": float(r), "mean": float(a),
                      "p5": float(b), "p95": float(c)} for r, a, b, c in zip(r_grid, mean, lo, hi)]
    return rows


def nominal(name: str) -> str:
    """Legend label: the nominal FVC from the folder suffix (RTM_2-2_50 -> 50 %)."""
    tail = name.rsplit("_", 1)[-1]
    return f"{tail} %" if tail.isdigit() else name


def plot(ens: dict, r_grid: np.ndarray, path: Path) -> None:
    import matplotlib.pyplot as plt

    from fftjax.utils.plotting import plasma_colors, save_figure, use_style

    use_style()
    names = list(dict.fromkeys(ens["sample"]))
    colors = plasma_colors(len(names))
    fig = plt.figure(figsize=(14, 8.5))
    gs = fig.add_gridspec(2, 3)
    a1, a2, a3 = (fig.add_subplot(gs[0, k]) for k in range(3))
    a4, a5 = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1:])
    for c, name in zip(colors, names):
        m = ens["sample"] == name
        label = f"{nominal(name)} ($\\bar\\phi$ = {ens['phi'][m].mean():.2f})"
        for ax, key in ((a1, "S2"), (a2, "chi"), (a3, "C2")):
            lo, hi = np.percentile(ens[key][m], [5, 95], axis=0)
            ax.fill_between(r_grid, lo, hi, color=c, alpha=0.2, lw=0)
            ax.plot(r_grid, ens[key][m].mean(axis=0), color=c, label=label)
        a4.hist(ens["phi"][m], bins=np.linspace(0, 1, 41).tolist(), density=True, histtype="step",
                color=c, lw=1.5, label=nominal(name))
    a2.axhline(0.0, color="k", lw=0.6)
    for ax, ylab in ((a1, "$S_2(r)$ [-]"), (a2, "$(S_2 - \\phi^2) / (\\phi - \\phi^2)$ [-]"),
                     (a3, "$C_2(r)$ [-]")):
        ax.set_xlabel("$r$ [$d$]")
        ax.set_ylabel(ylab)
    a1.legend()
    a4.set_xlabel("SVE $\\phi$ [-]")
    a4.set_ylabel("density [-]")
    a4.legend()
    # one SVE per sample, the one whose phi is closest to its ensemble median
    tiles = []
    for name in names:
        idx = np.flatnonzero(ens["sample"] == name)
        k = idx[np.argmin(np.abs(ens["phi"][idx] - np.median(ens["phi"][idx])))]
        tiles += [ens["windows"][k], np.full((ens["windows"].shape[1], 6), 2, np.uint8)]
    a5.imshow(np.hstack(tiles[:-1]), cmap="gray_r", vmin=0, vmax=2, interpolation="nearest")
    a5.set_title("median-$\\phi$ SVE per sample: " + ", ".join(map(nominal, names)), fontsize=9)
    a5.set_axis_off()
    fig.tight_layout()
    save_figure(fig, path, dpi=150)


FEATURES = {
    "S2":      lambda e: e["S2"],
    "S2+C2":   lambda e: np.hstack([e["S2"], e["C2"]]),
    "chi":     lambda e: e["chi"],
}


def reduce(ens: dict, features: str, k: int) -> tuple:
    """(basis, scores) of the pooled ensemble's feature matrix."""
    return pca(FEATURES[features](ens), k)


def plot_reduction(ens: dict, r_grid: np.ndarray, basis, scores: np.ndarray, features: str,
                   path: Path) -> None:
    import matplotlib.pyplot as plt

    from fftjax.utils.plotting import plasma_colors, save_figure, use_style

    use_style()
    names = list(dict.fromkeys(ens["sample"]))
    colors = plasma_colors(len(names))
    fig, ((a1, a2), (a3, a4)) = plt.subplots(2, 2, figsize=(11, 8.5))
    evr = basis.explained_variance_ratio
    ks = np.arange(1, len(evr) + 1)
    a1.bar(ks, 100 * evr, color=plasma_colors(1)[0], alpha=0.5, label="per component")
    a1.plot(ks, 100 * np.cumsum(evr), "o-", color="k", ms=4, label="cumulative")
    a1.set_xlabel("component [-]")
    a1.set_ylabel("explained variance [%]")
    a1.set_xticks(ks)
    a1.legend()
    nr = len(r_grid)
    for j, c in enumerate(plasma_colors(3)):
        a2.plot(r_grid, basis.components[j, :nr], color=c, label=f"PC{j + 1}")
        if basis.components.shape[1] >= 2 * nr:           # S2+C2: C2 part dashed
            a2.plot(r_grid, basis.components[j, nr:2 * nr], color=c, ls="--")
    a2.axhline(0.0, color="k", lw=0.6)
    a2.set_xlabel("$r$ [$d$]")
    a2.set_ylabel(f"loading ({features}) [-]")
    a2.legend()
    for c, name in zip(colors, names):
        m = ens["sample"] == name
        a3.scatter(scores[m, 0], scores[m, 1], s=8, color=c, alpha=0.6, lw=0, label=nominal(name))
        a4.scatter(ens["phi"][m], scores[m, 0], s=8, color=c, alpha=0.6, lw=0, label=nominal(name))
    a3.set_xlabel("PC1 [-]")
    a3.set_ylabel("PC2 [-]")
    a3.legend(markerscale=2)
    a4.set_xlabel("SVE $\\phi$ [-]")
    a4.set_ylabel("PC1 [-]")
    fig.tight_layout()
    save_figure(fig, path, dpi=150)


class GMM(NamedTuple):
    """Gaussian mixture: weights (k,), means (k, D), covariances (k, D, D)."""

    weights: np.ndarray
    means: np.ndarray
    covariances: np.ndarray

    def component_log_pdf(self, X: np.ndarray) -> np.ndarray:
        """(N, k) log(w_j N(x | mu_j, Sigma_j))."""
        X = np.atleast_2d(X)
        out = np.empty((X.shape[0], len(self.weights)))
        for j, (w, mu, cov) in enumerate(zip(self.weights, self.means, self.covariances)):
            Lc = np.linalg.cholesky(cov)
            z = np.linalg.solve(Lc, (X - mu).T)
            out[:, j] = (np.log(w) - 0.5 * np.sum(z ** 2, axis=0) - np.log(np.diag(Lc)).sum()
                         - 0.5 * X.shape[1] * np.log(2 * np.pi))
        return out

    def log_pdf(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(logsumexp(self.component_log_pdf(X), axis=1))

    def n_params(self) -> int:
        k, D = self.means.shape
        return k - 1 + k * D + k * D * (D + 1) // 2

    def bic(self, X: np.ndarray) -> float:
        return float(-2.0 * self.log_pdf(X).sum() + self.n_params() * np.log(len(X)))


def fit_gmm(X: np.ndarray, k: int, n_init: int = 10, max_iter: int = 1000, tol: float = 1e-9,
            reg: float = 1e-6, seed: int = 0) -> GMM:
    """EM fit with k-means++ starts; the best log-likelihood of n_init runs."""
    rng = np.random.default_rng(seed)
    N, D = X.shape
    eye = reg * np.trace(np.cov(X.T)) / D * np.eye(D)
    best, best_ll = None, -np.inf
    for _ in range(n_init):
        centers = [X[rng.integers(N)]]
        for _ in range(k - 1):                                      # k-means++ seeding
            d2 = np.min([np.sum((X - c) ** 2, axis=1) for c in centers], axis=0)
            centers.append(X[rng.choice(N, p=d2 / d2.sum())])
        resp = np.eye(k)[np.argmin([np.sum((X - c) ** 2, axis=1) for c in centers], axis=0)]
        ll_old = -np.inf
        g, ll = None, -np.inf
        for _ in range(max_iter):
            nk = resp.sum(axis=0) + 1e-12                           # M step
            means = resp.T @ X / nk[:, None]
            covs = np.stack([(resp[:, j, None] * (X - means[j])).T @ (X - means[j]) / nk[j] + eye
                             for j in range(k)])
            g = GMM(nk / N, means, covs)
            lp = g.component_log_pdf(X)                             # E step
            norm = np.asarray(logsumexp(lp, axis=1))
            resp = np.exp(lp - norm[:, None])
            ll = norm.sum()
            if ll - ll_old < tol * abs(ll):
                break
            ll_old = ll
        if ll > best_ll:
            best, best_ll = g, ll
    assert best is not None   # n_init >= 1
    return best


def fit_gmm_bic(X: np.ndarray, k_max: int) -> tuple[GMM, list[float]]:
    """Mixture with the lowest BIC over k = 1..k_max, and the BIC per k."""
    fits = [fit_gmm(X, k) for k in range(1, k_max + 1)]
    bics = [g.bic(X) for g in fits]
    return fits[int(np.argmin(bics))], bics


def hdr_level(g: GMM, X: np.ndarray, mass: float) -> float:
    """Density level enclosing ``mass`` of the samples X (highest-density region)."""
    return float(np.exp(np.quantile(g.log_pdf(X), 1.0 - mass)))


def plot_gmm(ens: dict, Z: np.ndarray, fits: dict, pooled: GMM, bics: dict, path: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse

    from fftjax.utils.plotting import plasma_colors, save_figure, use_style

    use_style()
    names = list(dict.fromkeys(ens["sample"]))
    colors = plasma_colors(len(names))
    pad = 0.1 * np.ptp(Z[:, :2], axis=0)
    x = np.linspace(Z[:, 0].min() - pad[0], Z[:, 0].max() + pad[0], 200)
    y = np.linspace(Z[:, 1].min() - pad[1], Z[:, 1].max() + pad[1], 200)
    XX, YY = np.meshgrid(x, y)
    grid = np.column_stack([XX.ravel(), YY.ravel()])

    def density2d(g: GMM) -> tuple[np.ndarray, GMM]:                # marginal over PC1, PC2
        m = GMM(g.weights, g.means[:, :2], g.covariances[:, :2, :2])
        return np.exp(m.log_pdf(grid)).reshape(XX.shape), m

    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(16, 5.2))
    for c, name in zip(colors, names):
        m = ens["sample"] == name
        a1.scatter(Z[m, 0], Z[m, 1], s=6, color=c, alpha=0.35, lw=0)
        dens, g2 = density2d(fits[name])
        levels = sorted(hdr_level(g2, Z[m, :2], q) for q in (0.9, 0.5))
        a1.contour(XX, YY, dens, levels=levels, colors=[c], linewidths=[1.0, 2.0])
        a1.plot([], [], color=c, label=f"{nominal(name)}: k = {len(fits[name].weights)}")
        a3.plot(range(1, len(bics[name]) + 1), bics[name], "o-", color=c, ms=4, label=nominal(name))
    a3.plot(range(1, len(bics["pooled"]) + 1), bics["pooled"], "s--", color="k", ms=4, label="pooled")
    dens, g2 = density2d(pooled)
    a2.contourf(XX, YY, dens, levels=12, cmap="plasma")
    a2.scatter(Z[:, 0], Z[:, 1], s=2, color="w", alpha=0.4, lw=0)
    for w, mu, cov in zip(g2.weights, g2.means, g2.covariances):    # 2-sigma ellipses
        val, vec = np.linalg.eigh(cov)
        a2.add_patch(Ellipse(mu, *(4 * np.sqrt(val[::-1])), angle=np.degrees(np.arctan2(*vec[::-1, 1])),
                             fill=False, color="w", lw=1.2))
        a2.annotate(f"{w:.2f}", mu, color="w", ha="center", va="center", fontsize=8)
    a1.set_title("per FVC, 50 % (thick) and 90 % mass", fontsize=9)
    a2.set_title(f"pooled, k = {len(pooled.weights)}, 2$\\sigma$ ellipses and weights", fontsize=9)
    for ax in (a1, a2):
        ax.set_xlabel("PC1 [-]")
        ax.set_ylabel("PC2 [-]")
    a1.legend()
    a3.set_xticks(range(1, len(bics["pooled"]) + 1))
    a3.set_xlabel("components $k$ [-]")
    a3.set_ylabel("BIC [-]")
    a3.legend()
    fig.tight_layout()
    save_figure(fig, path, dpi=150)


def main() -> None:
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    p.add_argument("samples", nargs="*", default=sorted(str(s) for s in Path("data/microscopy").glob("*")))
    p.add_argument("--sve-edge", default="auto",
                   help="SVE edge in fiber diameters, or auto: from --e-rel and --n-sim (default auto)")
    p.add_argument("--n-sim", type=int, default=50, help="SVEs simulated per sample (default 50)")
    p.add_argument("--e-rel", type=float, default=0.05,
                   help="target relative error of the mean FVC over n_sim SVEs (default 0.05)")
    p.add_argument("--um-per-px", type=float, default=0.0584,
                   help="micrograph pixel size, for lengths in um (default 0.0584; 0 = report in d only)")
    p.add_argument("--px-per-d", type=float, default=24.0, help="pixels per fiber diameter (default 24)")
    p.add_argument("--coarsen", type=Fraction, default=None,
                   help="fixed coarsening factor of the micrograph pixels, also a fraction as 5/2 "
                        "(default: per image round(d_px / px_per_d))")
    p.add_argument("--overlap", type=float, default=0.0,
                   help="shared fraction of the edge between neighboring windows (default 0: none)")
    p.add_argument("--rotate", action="store_true",
                   help="turn every micrograph by 90 degrees: x (the load direction) is the image's horizontal")
    p.add_argument("--out", default="output/paper/spr_active_learning")
    p.add_argument("--features", choices=list(FEATURES), default="chi", help="PCA features (default chi)")
    p.add_argument("--gmm-dims", type=int, default=2, help="PC scores the mixtures are fitted on (default 2)")
    p.add_argument("--gmm-max", type=int, default=5, help="largest number of mixture components (default 5)")
    p.add_argument("--n-components", type=int, default=10, help="components kept (default 10)")
    p.add_argument("--recompute", action="store_true", help="ignore a cached ensemble.npz")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---- stage size --------------------------------------------------------
    if not 0.0 <= args.overlap < 1.0:
        sys.exit("--overlap must be in [0, 1)")
    grids = load_grids(args.samples, args.px_per_d, args.coarsen, args.rotate)
    # Window lengths in um from the pixels actually cut: the coarsening factor is
    # rounded (118 px per d -> 5, i.e. 23.7 coarse px per d, not --px-per-d).
    factor = float(args.coarsen) if args.coarsen else np.median(
        [max(1, round(d / args.px_per_d)) for images in grids.values() for _, _, d in images])
    px_um = factor * args.um_per_px if args.um_per_px > 0 else None
    edge_um = (lambda e: round(e * args.px_per_d) * px_um) if px_um else None
    edge_max = max(min(g.shape) for images in grids.values() for _, g, _ in images) / args.px_per_d
    study = window_size_study(grids, args.px_per_d, np.arange(2.0, edge_max + 1e-9, 0.5), args.n_sim)
    chosen = choose_edge(study, args.e_rel, args.n_sim)
    if args.sve_edge == "auto":
        if chosen is None:
            sys.exit(f"no SVE edge up to {edge_max:.1f} d meets e_rel <= {args.e_rel:g} for n_sim = "
                     f"{args.n_sim} in every sample: raise --e-rel or --n-sim, or set --sve-edge")
        args.sve_edge = chosen
    else:
        args.sve_edge = float(args.sve_edge)
    if edge_um:
        for r in study:
            r["edge_um"] = edge_um(r["edge_d"])
    write_csv(out / "window_size.csv", study)
    plot_window_size(study, args.e_rel, args.sve_edge, args.n_sim, edge_um, out / "window_size.png")

    um = (lambda e: f" = {edge_um(e):.1f} um") if edge_um else (lambda e: "")
    print(f"\nSVE edge for e_rel <= {100 * args.e_rel:g} % with n_sim = {args.n_sim} per sample")
    print(f"  smallest edge meeting it: " + (f"{chosen:g} d{um(chosen)}" if chosen is not None else "none"))
    print(f"  using {args.sve_edge:g} d{um(args.sve_edge)}")
    for r in study:
        if r["edge_d"] == args.sve_edge:
            print(f"  {nominal(r['sample']):<6s} {r['windows']:>5d} windows  phi {r['phi_mean']:.3f} "
                  f"± {r['phi_std']:.3f}  e_rel {100 * r['e_rel']:.2f} %")
    print(f"-> {out}/window_size.csv, window_size.png")

    # ---- stage describe ----------------------------------------------------
    settings = json.dumps({k: v for k, v in vars(args).items() if k in ("samples", "sve_edge", "px_per_d")}
                          | ({"coarsen": str(args.coarsen)} if args.coarsen else {})
                          | ({"overlap": args.overlap} if args.overlap else {})
                          | ({"rotate": True} if args.rotate else {}))
    cache = out / "ensemble.npz"
    cached = np.load(cache) if cache.exists() and not args.recompute else None
    if cached is not None and str(cached["settings"]) == settings and "labels" in cached:
        print(f"reusing {cache} (--recompute to redo)")
        ens = dict(np.load(cache))
        r_grid = ens.pop("r")
        ens.pop("settings")
    else:
        r_grid = np.linspace(0.0, args.sve_edge / 2, 61)
        ens = build_ensemble(grids, args.px_per_d, args.sve_edge, r_grid, args.overlap)
        np.savez_compressed(cache, r=r_grid, settings=settings, **ens)

    summary = summarize(ens, r_grid)
    write_csv(out / "ensemble_summary.csv", summary)
    write_csv(out / "ensemble_curves.csv", curve_rows(ens, r_grid))
    plot(ens, r_grid, out / "ensemble.png")

    print(f"\n{'sample':<12s}{'images':>7s}{'SVEs':>6s}{'phi':>14s}{'clusters':>10s}{'C2/S2(d)':>10s}")
    for s in summary:
        print(f"{s['sample']:<12s}{s['images']:>7d}{s['windows']:>6d}"
              f"{s['phi_mean']:>8.3f} ± {s['phi_std']:.3f}{s['clusters_mean']:>10.1f}{s['C2_over_S2_at_d']:>10.2f}")
    print(f"-> {out}/ensemble.npz, ensemble_summary.csv, ensemble_curves.csv, ensemble.png")

    # ---- stage reduce ------------------------------------------------------
    basis, scores = reduce(ens, args.features, args.n_components)
    X = FEATURES[args.features](ens)
    np.savez_compressed(out / "reduced.npz", features=X, scores=scores, components=basis.components,
                        mean=basis.mean, singular_values=basis.singular_values,
                        explained_variance_ratio=basis.explained_variance_ratio,
                        sample=ens["sample"], image=ens["image"], phi=ens["phi"], r=r_grid,
                        feature_set=args.features)
    k_out = min(5, scores.shape[1])
    write_csv(out / "reduction_scores.csv", [
        {"sample": s_, "image": im, "phi": float(ph), **{f"PC{j + 1}": float(v[j]) for j in range(k_out)}}
        for s_, im, ph, v in zip(ens["sample"], ens["image"], ens["phi"], scores)])
    plot_reduction(ens, r_grid, basis, scores, args.features, out / "reduction.png")

    evr = basis.explained_variance_ratio
    cum = np.cumsum(evr)
    err = np.linalg.norm(X - basis.inverse_transform(scores[:, :3] @ np.eye(3, len(evr))), axis=1)
    print(f"\nPCA of {args.features} ({X.shape[0]} SVEs x {X.shape[1]} features)")
    print("  component    " + "".join(f"{j + 1:>7d}" for j in range(len(evr))))
    print("  explained %  " + "".join(f"{100 * v:>7.2f}" for v in evr))
    print("  cumulative % " + "".join(f"{100 * v:>7.2f}" for v in cum))
    print("  corr(PC, phi)" + "".join(f"{np.corrcoef(scores[:, j], ens['phi'])[0, 1]:>7.2f}"
                                       for j in range(len(evr))))
    print(f"  components for 95 / 99 / 99.9 %: "
          + " / ".join(str(int(np.searchsorted(cum, q)) + 1) for q in (0.95, 0.99, 0.999)))
    print(f"  3-PC reconstruction error (rel. L2): median {np.median(err / np.linalg.norm(X, axis=1)):.4f}")
    print(f"-> {out}/reduced.npz, reduction_scores.csv, reduction.png")

    # ---- stage density -----------------------------------------------------
    Z = scores[:, :args.gmm_dims]
    fits, bics = {}, {}
    for name in dict.fromkeys(ens["sample"]):
        fits[name], bics[name] = fit_gmm_bic(Z[ens["sample"] == name], args.gmm_max)
    pooled, bics["pooled"] = fit_gmm_bic(Z, args.gmm_max)
    as_dict = lambda g, b: {"k": len(g.weights), "weights": g.weights.tolist(), "means": g.means.tolist(),
                            "covariances": g.covariances.tolist(), "bic": b}
    (out / "gmm.json").write_text(json.dumps({
        "features": args.features, "dims": args.gmm_dims,
        "samples": {n: as_dict(fits[n], bics[n]) for n in fits},
        "pooled": as_dict(pooled, bics["pooled"])}, indent=1))
    plot_gmm(ens, Z, fits, pooled, bics, out / "gmm.png")

    print(f"\nGaussian mixtures on PC1..PC{args.gmm_dims} ({args.features})")
    for name, g in [*fits.items(), ("pooled", pooled)]:
        m = slice(None) if name == "pooled" else ens["sample"] == name
        print(f"  {nominal(name) if name != 'pooled' else 'pooled':<8s} k = {len(g.weights)}  "
              f"mean log-density {g.log_pdf(Z[m]).mean():6.2f}  weights "
              + " ".join(f"{w:.2f}" for w in g.weights))
        for w, mu in zip(g.weights, g.means):
            print(f"{'':12s}w {w:.2f}  mean " + " ".join(f"{v:+.3f}" for v in mu))
    # how well each FVC's mixture tells its SVEs from the others: mean log-likelihood matrix
    print("  mean log-density of row-sample SVEs under column-sample mixture:")
    print("  " + " " * 8 + "".join(f"{nominal(n):>8s}" for n in fits))
    for a in fits:
        Za = Z[ens["sample"] == a]
        print(f"  {nominal(a):<8s}" + "".join(f"{fits[b].log_pdf(Za).mean():>8.2f}" for b in fits))
    print(f"-> {out}/gmm.json, gmm.png")


if __name__ == "__main__":
    main()
