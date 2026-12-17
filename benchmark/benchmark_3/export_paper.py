"""
Paper assets of Fig. benchmark 3 from one benchmark_3.slurm job: per solver and GPU
count ``walltime_<solver>_<n>gpu_<date>.csv`` (N_v, solve [s], jit [s], read [s]),
``speedup_<date>.csv`` (S at the largest grid solved on every GPU count) and
``speedup_surface_ls_rotated_<date>.dat`` (S over n_d and N_v, pgfplots surf), plus a
copy of each run's results JSON. Writes new date-stamped files, never overwrites.

    python benchmark/benchmark_3/export_paper.py output/benchmark/benchmark_3/slurm_<id> \
        <paper>/figures/fig_benchmark_3/assets
"""

import argparse
import glob
import json
import math
import os
import shutil

SOLVERS = ("ls_rotated", "ls_standard", "displacement", "galerkin")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("job_dir")
    p.add_argument("assets")
    p.add_argument("--surface-solver", default="ls_rotated")
    args = p.parse_args()
    job = os.path.basename(os.path.normpath(args.job_dir)).removeprefix("slurm_")

    runs, date = {}, None
    for g in (1, 2, 3, 4):
        path = sorted(glob.glob(os.path.join(args.job_dir, f"gpu{g}", "results_*.json")))[-1]
        data = json.load(open(path))
        date = data["generated"]
        runs[g] = {(r["solver_label"], r["Nv_file"]): r for r in data["results"] if r.get("converged")}
        dst = os.path.join(args.assets, f"results_{date}_{g}gpu.json")
        if not os.path.exists(dst):
            shutil.copy(path, dst)

    def write(name, text):
        path = os.path.join(args.assets, name)
        if os.path.exists(path):
            raise SystemExit(f"exists, not overwritten: {path}")
        open(path, "w").write(text)
        print("->", path)

    for s in SOLVERS:
        for g, res in runs.items():
            rows = sorted((nv, r) for (sl, nv), r in res.items() if sl == s)
            write(f"walltime_{s}_{g}gpu_{date}.csv", "".join(
                f"{nv},{r['solve_time_s']},{r['jit_time_s']},{r['read_time_s']}\n" for nv, r in rows))

    def speedups(s):
        common = sorted(set.intersection(*({nv for (sl, nv) in res if sl == s} for res in runs.values())))
        return common, {(g, nv): runs[1][(s, nv)]["solve_time_s"] / runs[g][(s, nv)]["solve_time_s"]
                        for g in runs for nv in common}

    lines = ["n,ideal," + ",".join(SOLVERS)]
    big = {s: speedups(s)[0][-1] for s in SOLVERS}
    for g in runs:
        lines.append(f"{g},{g}," + ",".join(f"{speedups(s)[1][(g, big[s])]:.4f}" for s in SOLVERS))
    write(f"speedup_{date}.csv", "\n".join(lines) + "\n")

    # Surface: superlinear points (S > n_d) are rejected as outliers and replaced by
    # linear interpolation in log10(N_v) between the neighbouring grids.
    common, S = speedups(args.surface_solver)
    notes = []
    for g in runs:
        for i, nv in enumerate(common):
            if S[(g, nv)] > g and 0 < i < len(common) - 1:
                a, b = common[i - 1], common[i + 1]
                w = (math.log10(nv) - math.log10(a)) / (math.log10(b) - math.log10(a))
                notes.append(f"# Outlier rejected: n_d={g}, N_v={nv} (measured S={S[(g, nv)]:.4f}), "
                             "replaced by linear interpolation in log10(N_v) between neighbors")
                S[(g, nv)] = (1 - w) * S[(g, a)] + w * S[(g, b)]
    body = "\n\n".join("\n".join(f"{g} {nv} {S[(g, nv)]:.4f}" for g in runs) for nv in common)
    write(f"speedup_surface_{args.surface_solver}_{date}.dat",
          f"# Strong-scaling speedup S = t_wall(1 GPU)/t_wall(n_d GPUs), {args.surface_solver}, "
          f"Slurm job {job}\n" + "".join(n + "\n" for n in notes) + "# n_d N_v S\n" + body + "\n")
    print(f"surface rows (grids): {len(common)}; speedup at N_v = {big}")


if __name__ == "__main__":
    main()
