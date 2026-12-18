"""
Integral range and RVE / SVE size of segmented fiber micrographs (Kanit et al. 2003),
each sample (fiber volume content) taken as one ensemble of fiber distributions.

Per image: fiber fraction phi, fiber diameter d (median equivalent diameter of the
instances), and the covariance integral range A_cov from the non-periodic S2 (fiber
packing). Per sample, pooled over all images: the variance of phi over all windows
of edge l about the ensemble mean, D2(V), fitted as phi (1 - phi) (A / V)^alpha;
the RVE edge for a relative error eps of phi (one realization), the number of SVEs
of a given edge for the same eps, and the distribution of the local phi in windows
of --local-edges (the fiber fractions to draw SVEs at). Lengths in d.

    python scripts/postprocessing/micrograph_rve.py                 # data/microscopy/*
    python scripts/postprocessing/micrograph_rve.py data/microscopy/RTM_2-2_50 --coarsen 1

Writes <out>.json and <out>.png (A(R), D2(V), local phi distribution).
"""

import fftjax.utils.precision  # noqa: F401 -- side effect: configures JAX (X64, no GPU prealloc)

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from fftjax.descriptors import two_point_correlation  # noqa: E402
from fftjax.descriptors.representative import (  # noqa: E402
    fit_integral_range, integral_range_covariance, n_realizations, rve_volume, window_fractions,
)
from fftjax.utils.io.reader import read_segmentation  # noqa: E402

FIT_MIN_V = 9.0   # fit D2(V) on windows of at least 3 d x 3 d


def coarsen(mask: np.ndarray, f: int) -> np.ndarray:
    """Block majority over f x f pixels."""
    if f == 1:
        return mask.astype(np.int8)
    h, w = (s // f * f for s in mask.shape)
    return (mask[:h, :w].reshape(h // f, f, w // f, f).mean(axis=(1, 3)) >= 0.5).astype(np.int8)


def analyse_image(path: Path, f: int, r_cov: float, edges: np.ndarray, local_edges: list[float]) -> dict:
    labels = read_segmentation(path)
    _, area = np.unique(labels[labels > 0], return_counts=True)
    d = 2.0 * np.sqrt(np.median(area) / np.pi) / f                 # fiber diameter, coarse px
    g = coarsen(labels > 0, f)[..., None]
    n = g.shape
    phi = float(g.mean())
    L = tuple(m / d for m in n[:2]) + (1.0,)                        # lengths in d
    R, A_R = integral_range_covariance(two_point_correlation(g, n, periodic=False), phi, L)
    windows = []                                                    # (V, sum, sum of squares, count)
    for e in edges:
        x, V = window_fractions(g, n, L, e)
        if x.size:
            windows.append([V, float(x.sum()), float((x ** 2).sum()), int(x.size)])
    grid = np.linspace(0.0, 10.0, 101)
    return {
        "file": path.name, "phi": phi, "d_px": d * f, "n_fibers": int(area.size),
        "size_d": [float(L[0]), float(L[1])], "A_cov": float(A_R[np.searchsorted(R, r_cov)]),
        "A_R": np.interp(grid, R, A_R).tolist(), "R": grid.tolist(), "windows": windows,
        "local": {str(e): window_fractions(g, n, L, e)[0].tolist() for e in local_edges},
    }


def ensemble_variance(images: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(V, D2, count)`` over all windows of all images, about the ensemble mean; the last
    point is the whole images."""
    V, D2, cnt = [], [], []
    for k in range(min(len(im["windows"]) for im in images)):
        rows = np.array([im["windows"][k] for im in images])
        N, S, Q = rows[:, 3].sum(), rows[:, 1].sum(), rows[:, 2].sum()
        V.append(rows[:, 0].mean())
        D2.append((Q - S * S / N) / (N - 1))
        cnt.append(int(N))
    phi = np.array([im["phi"] for im in images])
    V.append(np.mean([im["size_d"][0] * im["size_d"][1] for im in images]))
    D2.append(phi.var(ddof=1))
    cnt.append(len(images))
    return np.array(V), np.array(D2), np.array(cnt)


def summarize(images: list[dict], eps: list[float], sve_edges: list[float]) -> dict:
    phi = np.array([im["phi"] for im in images])
    pb = float(phi.mean())
    D2p = pb * (1 - pb)
    V, D2, cnt = ensemble_variance(images)
    use = V >= FIT_MIN_V
    A1, _ = fit_integral_range(V[use], D2[use], D2p)
    A, alpha = fit_integral_range(V[use], D2[use], D2p, alpha=None)
    local = {}
    for e in images[0]["local"]:
        x = np.concatenate([im["local"][e] for im in images])
        local[e] = {"n": int(x.size), "mean": float(x.mean()), "std": float(x.std(ddof=1)),
                    "p5_50_95": np.percentile(x, [5, 50, 95]).tolist()}
    return {
        "n_images": len(images), "phi_mean": pb, "phi_std_images": float(phi.std(ddof=1)),
        "d_px": float(np.median([im["d_px"] for im in images])),
        "image_size_d": np.median([im["size_d"] for im in images], axis=0).tolist(),
        "A_cov": float(np.median([im["A_cov"] for im in images])),
        "V": V.tolist(), "D2": D2.tolist(), "count": cnt.tolist(),
        "A": A, "alpha": alpha, "A_alpha1": A1,
        "rve_edge_d": {str(e): float(np.sqrt(rve_volume(A, D2p, pb, e, alpha=alpha))) for e in eps},
        "rve_edge_d_alpha1": {str(e): float(np.sqrt(rve_volume(A1, D2p, pb, e))) for e in eps},
        "sve_count": {str(e): {str(l): n_realizations(l * l, A, D2p, pb, e, alpha=alpha)
                               for l in sve_edges} for e in eps},
        "local_phi": local,
    }


def plot(results: dict, out: Path) -> None:
    import matplotlib.pyplot as plt

    from fftjax.utils.plotting import plasma_colors, save_figure, use_style

    use_style()
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15, 4.2))
    for c, (name, res) in zip(plasma_colors(len(results)), results.items()):
        ims, s = res["images"], res["summary"]
        a1.plot(ims[0]["R"], np.mean([im["A_R"] for im in ims], axis=0), color=c,
                label=f"{name} ($\\phi$ = {s['phi_mean']:.2f})")
        V = np.array(s["V"])
        a2.loglog(V, s["D2"], "o", color=c, ms=4)
        Vf = np.geomspace(FIT_MIN_V, V.max(), 50)
        a2.loglog(Vf, s["phi_mean"] * (1 - s["phi_mean"]) * (s["A"] / Vf) ** s["alpha"], color=c,
                  label=f"A = {s['A']:.2f} $d^2$, $\\alpha$ = {s['alpha']:.2f}")
        for e, ls in zip(s["local_phi"], ["--", "-", ":"]):
            x = np.concatenate([im["local"][e] for im in ims])
            a3.hist(x, bins=np.linspace(0, 1, 41), density=True, histtype="step", color=c, ls=ls,
                    label=f"{name}, {float(e):g} $d$")
    a1.set_xlabel("$R$ [$d$]")
    a1.set_ylabel("$A(R)$ (one image) [$d^2$]")
    a1.legend()
    a2.set_xlabel("$V$ [$d^2$]")
    a2.set_ylabel("$D^2_\\phi(V)$ (ensemble) [-]")
    a2.legend()
    a3.set_xlabel("local $\\phi$ [-]")
    a3.set_ylabel("density [-]")
    a3.legend(fontsize=7)
    fig.tight_layout()
    save_figure(fig, out, dpi=150)


def main() -> None:
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    p.add_argument("samples", nargs="*", default=sorted(str(s) for s in Path("data/microscopy").glob("*")))
    p.add_argument("--coarsen", type=int, default=2, help="block-majority factor (default 2)")
    p.add_argument("--r-cov", type=float, default=3.0, help="covariance cutoff R in d (default 3)")
    p.add_argument("--eps", type=float, nargs="+", default=[0.05, 0.10])
    p.add_argument("--sve-edges", type=float, nargs="+", default=[2, 5, 10, 20], help="SVE edges in d")
    p.add_argument("--local-edges", type=float, nargs="+", default=[5, 10], help="local-phi windows in d")
    p.add_argument("--pixel-size", type=float, default=None, help="um per pixel, for um output")
    p.add_argument("--out", default="output/descriptors/micrograph_rve")
    args = p.parse_args()

    edges = np.geomspace(0.5, 12.0, 12)                             # window edges in d
    results = {}
    for sample in map(Path, args.samples):
        files = sorted(sample.rglob("*.h5"))
        print(f"{sample.name}: {len(files)} images")
        images = []
        for k, f in enumerate(files):
            im = analyse_image(f, args.coarsen, args.r_cov, edges, args.local_edges)
            images.append(im)
            print(f"  [{k + 1:3d}/{len(files)}] {f.name}: phi {im['phi']:.3f}  d {im['d_px']:.0f} px  "
                  f"A_cov {im['A_cov']:.2f} d^2", flush=True)
        s = summarize(images, args.eps, args.sve_edges)
        if args.pixel_size:
            s["d_um"] = s["d_px"] * args.pixel_size
        results[sample.name] = {"summary": s, "images": images}
        print(f"  phi {s['phi_mean']:.3f} +- {s['phi_std_images']:.3f} (images);  A_cov {s['A_cov']:.2f} d^2;  "
              f"ensemble A {s['A']:.2f} d^2, alpha {s['alpha']:.2f} (alpha = 1: A {s['A_alpha1']:.2f})")
        for e in args.eps:
            print(f"  eps {e:.0%}: RVE edge {s['rve_edge_d'][str(e)]:.1f} d "
                  f"(alpha = 1: {s['rve_edge_d_alpha1'][str(e)]:.1f} d);  SVEs needed "
                  + ", ".join(f"{l:g} d: {c}" for l, c in zip(args.sve_edges, s["sve_count"][str(e)].values())))
        for e, st in s["local_phi"].items():
            print(f"  local phi, {float(e):g} d windows: {st['mean']:.3f} +- {st['std']:.3f}, 5/50/95 % "
                  + " / ".join(f"{v:.3f}" for v in st["p5_50_95"]))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps({"settings": vars(args), "samples": results}, indent=1))
    plot(results, out.with_suffix(".png"))
    print(f"-> {out.with_suffix('.json')}, {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
