"""
Merge the per-run results of one benchmark_3.slurm job into a single JSON file
for the documentation's BenchmarkChart (docs/docs/documentation/benchmark.mdx).

Reads every ``<run>/results_*.json`` below the job folder, where ``<run>`` is
``gpu<n>`` (n GPUs) or ``cpu<k>`` (k CPU devices), and writes one row per grid
with, for each solver ``f`` and run ``r``:

    {f}_{r}_run_ms   steady-state solve time (2nd solve, JIT excluded)
    {f}_{r}_jit_ms   first solve, including XLA compilation
    {f}_{r}_mem_gib  device memory of the problem on the first device (GPU only)
    {f}_{r}_speedup  run time of the 1-device run of the same backend / this run
    {f}_E_GPa        homogenized modulus of the unpadded 1-device run

Grids that a run could not solve (out of memory) simply have no key for it.
Rerun after more runs (e.g. the CPU series) have been downloaded:

    python benchmark/benchmark_3/export_docs.py output/benchmark/benchmark_3/slurm_<id>
"""

import argparse
import glob
import json
import os
import re

SOLVERS = {"ls_rotated": "ls_rot", "ls_standard": "ls_std", "displacement": "dbfft", "galerkin": "fg"}
DEFAULT_OUT = os.path.join(os.path.dirname(__file__), "..", "..", "docs", "static", "data",
                           "capella-h100", "benchmark_3_texgen_weave.json")


def load_runs(job_dir: str) -> dict[str, dict]:
    """run label ('gpu1', 'cpu6', ...) -> the newest results file of that run."""
    runs = {}
    for path in sorted(glob.glob(os.path.join(job_dir, "*", "results_*.json"))):
        label = os.path.basename(os.path.dirname(path))
        if re.fullmatch(r"(gpu|cpu)\d+", label):
            runs[label] = json.load(open(path))
    if not runs:
        raise SystemExit(f"no <gpu|cpu><n>/results_*.json below {job_dir}")
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("job_dir", help="output/benchmark/benchmark_3/slurm_<id>")
    parser.add_argument("--out", default=DEFAULT_OUT, help="docs data file to write")
    parser.add_argument("--machine", default="Capella (ZIH, TU Dresden) · 4x NVIDIA H100")
    args = parser.parse_args()

    runs = load_runs(args.job_dir)
    rows: dict[int, dict] = {}
    for label, data in runs.items():
        for r in data["results"]:
            if not r.get("converged"):
                continue
            nv = int(r["Nv_file"])
            row = rows.setdefault(nv, {"elements": nv, "n": "x".join(map(str, r["n_file"]))})
            f = SOLVERS[r["solver_label"]]
            row[f"{f}_{label}_run_ms"] = 1e3 * r["solve_time_s"]
            row[f"{f}_{label}_jit_ms"] = 1e3 * r["jit_time_s"]
            if r.get("problem_device_mb") is not None:
                row[f"{f}_{label}_mem_gib"] = r["problem_device_mb"] / 1024.0
            if r.get("padded"):
                row[f"{f}_{label}_n_solved"] = "x".join(map(str, r["n"]))
            if label in ("gpu1", "cpu1"):
                row[f"{f}_E_GPa"] = r["E_eff_MPa"] / 1e3

    # speedup against the 1-device run of the same backend
    for row in rows.values():
        for f in SOLVERS.values():
            for label in runs:
                base = row.get(f"{f}_{label[:3]}1_run_ms")
                t = row.get(f"{f}_{label}_run_ms")
                if base and t:
                    row[f"{f}_{label}_speedup"] = base / t

    any_run = next(iter(runs.values()))
    out = {
        "generated": any_run["generated"],
        "machine": args.machine,
        "backend": "+".join(sorted({d["backend"] for d in runs.values()})),
        "runs": sorted(runs, key=lambda s: (s[:3], int(s[3:]))),
        "local_devices": max(d.get("device_count", 1) for d in runs.values()),
        "job": os.path.basename(os.path.normpath(args.job_dir)),
        "materials": any_run.get("materials"),
        "eps_bar": any_run.get("eps_bar"),
        "solver": any_run.get("solver"),
        "results": [rows[k] for k in sorted(rows)],
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"{len(out['results'])} grids, runs {out['runs']} -> {args.out}")


if __name__ == "__main__":
    main()
