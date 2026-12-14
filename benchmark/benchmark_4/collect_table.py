"""
Merge the gpu / cpu / cpu_sharded runs of benchmark_4.slurm into one table
for tab:benchmark_4_solvers: per (loading, solver) the solve wall time on each
platform, the peak macroscopic stress and the strain at that peak.

Reads   <out>/<label>/solver_comparison_summary.csv   (written by pff_single_notch.py)
Writes  <out>/t_wall.csv   one row per (loading, solver), plain numbers
        <out>/t_wall.tex   the table body rows, ready to paste into the paper

t_wall_* excludes the untimed warm-up increment (t_warmup_*).
Stress and strain come from the cpu run (else gpu, else cpu_sharded);
peak_stress_spread_MPa is max - min over the runs that finished, a check that
all platforms agree. A missing run (failed or not run) is empty in the CSV and
\\tbd{XX} in the LaTeX.

    python benchmark/benchmark_4/collect_table.py output/benchmark/benchmark_4/slurm_<jobid>
"""

import csv
import os
import sys

RUNS = ("gpu", "cpu", "cpu_sharded")          # column order of the paper table
REFERENCE_ORDER = ("cpu", "gpu", "cpu_sharded")
SOLVER_ORDER = ("ls_rotated", "ls_standard", "displacement", "galerkin")
LOADING_ORDER = ("tension", "shear")
# Reference row closing each loading block, as in the paper table.
LATEX_REFERENCE = {
    "tension": r"\cite{schneider_fftbased_2025} & --- & --- & \num{1800}$^\dagger$ & \num{186.37} & \num{0.837}",
    "shear":   r"\cite{schneider_fftbased_2025} & --- & --- & \num{1140}$^\dagger$ (\num{2040})$^\ddagger$"
               r" & \num{119.06} & \num{0.930}",
}
LATEX_SOLVER = {
    "ls_rotated":   r"\ac{LS} (rot.)",
    "ls_standard":  r"\ac{LS} (std.)",
    "displacement": r"\ac{DBFFT}",
    "galerkin":     r"\ac{FG}",
}


def read_runs(out: str) -> dict[str, dict[tuple[str, str], dict]]:
    runs = {}
    for label in RUNS:
        path = os.path.join(out, label, "solver_comparison_summary.csv")
        if not os.path.isfile(path):
            continue
        with open(path, newline="") as fh:
            runs[label] = {(r["loading"], r["solver_label"]): r for r in csv.DictReader(fh)}
    return runs


def ordered_keys(runs) -> list[tuple[str, str]]:
    keys = {k for rows in runs.values() for k in rows}

    def rank(k):
        lo, so = k
        return (LOADING_ORDER.index(lo) if lo in LOADING_ORDER else 99,
                SOLVER_ORDER.index(so) if so in SOLVER_ORDER else 99, lo, so)
    return sorted(keys, key=rank)


def main(out: str) -> None:
    runs = read_runs(out)
    if not runs:
        raise SystemExit(f"no solver_comparison_summary.csv under {out}/{{{','.join(RUNS)}}}")

    rows = []
    for loading, solver in ordered_keys(runs):
        found = {lab: runs[lab][(loading, solver)] for lab in RUNS
                 if lab in runs and (loading, solver) in runs[lab]}
        ref = next(found[lab] for lab in REFERENCE_ORDER if lab in found)
        peaks = [float(r["peak_stress_MPa"]) for r in found.values()]
        rows.append({
            "loading": loading,
            "solver": solver,
            **{f"t_wall_{lab}_s": (f"{float(found[lab]['total_time_s']):.2f}" if lab in found else "")
               for lab in RUNS},
            **{f"t_warmup_{lab}_s": (f"{float(found[lab].get('warmup_s') or 0):.2f}" if lab in found else "")
               for lab in RUNS},
            "peak_stress_MPa": f"{float(ref['peak_stress_MPa']):.2f}",
            "eps_at_peak_1e-3": f"{1e3 * float(ref['eps_at_peak_stress']):#.3g}",
            "peak_stress_spread_MPa": f"{max(peaks) - min(peaks):.3g}",
            "stress_from": next(lab for lab in REFERENCE_ORDER if lab in found),
            "n_steps": ref["n_steps"],
            "fails_mech_helm": ";".join(f"{lab}:{found[lab]['n_mech_fail']}/{found[lab]['n_helm_fail']}"
                                        for lab in found),
            "toler_lin": ref.get("toler_lin", ""),
            "toler_helm": ref.get("toler_helm", ""),
            "toler_st_abs": ref.get("toler_st_abs", ""),
            "toler_st_rel": ref.get("toler_st_rel", ""),
        })

    csv_path = os.path.join(out, "t_wall.csv")
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    def num(v, mark=""):
        return rf"\num{{{v}}}{mark}" if v else rf"\tbd{{XX}}{mark}"

    lines = []
    loadings = [lo for lo in LOADING_ORDER if any(r["loading"] == lo for r in rows)]
    loadings += sorted({r["loading"] for r in rows} - set(loadings))
    for li, loading in enumerate(loadings):
        block = [r for r in rows if r["loading"] == loading]
        if li:
            lines.append(r"        \addlinespace")
        n_rows = len(block) + (loading in LATEX_REFERENCE)
        for k, r in enumerate(block):
            head = (rf"\multirow{{{n_rows}}}{{*}}{{\rotatebox{{90}}{{{loading.capitalize()}}}}}"
                    if k == 0 else "")
            cells = [head, LATEX_SOLVER.get(r["solver"], r["solver"]),
                     num(r["t_wall_gpu_s"]), num(r["t_wall_cpu_s"]),
                     num(r["t_wall_cpu_sharded_s"], r"$^\ast$"),
                     num(r["peak_stress_MPa"]), num(r["eps_at_peak_1e-3"])]
            lines.append("        " + " & ".join(cells) + r" \\")
        if loading in LATEX_REFERENCE:
            lines.append("         & " + LATEX_REFERENCE[loading] + r" \\")
    tex_path = os.path.join(out, "t_wall.tex")
    with open(tex_path, "w") as fh:
        fh.write("% generated by benchmark/benchmark_4/collect_table.py; "
                 f"tolerances lin={rows[0]['toler_lin']} helm={rows[0]['toler_helm']} "
                 f"st_abs={rows[0]['toler_st_abs']} st_rel={rows[0]['toler_st_rel']}\n")
        fh.write("\n".join(lines) + "\n")

    with open(csv_path) as fh:
        print(fh.read())
    print(f"Written -> {csv_path}\n          {tex_path}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
