#!/bin/bash
# Sensitivity of the paper's cure -> fracture chain (scripts/paper/spr_simulate.py) to the
# interphase strength and to the phase-field length l0, on a subset of micrograph SVEs.
# One Slurm array task per variant, one GPU each; every variant is the paper setup
# (configs/simulation/spr_simulate.yaml: matrix 95 MPa, shell 43 MPa, l0 = 4 dx at 576^2)
# with ONE parameter changed:
#
#   base      shell 43 MPa, l0 4 dx       reference, equals output/paper/paper_final/fracture_shell_43
#   si<S>     shell strength S MPa        STRENGTHS (default "40 50")
#   l0_<N>dx  l0 = N voxels               L0_DX     (default "3 6")
#
# What a variant changes, beyond the one number:
# - The fiber Gc is not derived by spr_simulate.py, the config holds it as a number equal to
#   the shell's Gc_eff = 3 l0 (16 strength / 9)^2 / E. It is recomputed here for every variant.
# - With l0, the shell thickness geometry.interphase_um follows (the shell is one l0 thick in
#   the paper setup). TIE_SHELL=0 keeps it at the base thickness instead.
# - The strengths stay, so the Gc_eff of matrix and shell scale with l0 (strength-based AT2).
# Not changed: grid, fiber gap, stepping, tolerances, warm start, cure card.
#
#   slurm/submit.sh scripts/paper/spr_sensitivity.sh                      # all 5 default variants
#   slurm/submit.sh --array=0 scripts/paper/spr_sensitivity.sh            # only the base
#   STRENGTHS="35 40 46 50" slurm/submit.sh --array=0-6 scripts/paper/spr_sensitivity.sh
#   SVES="25 352" CURE="1" slurm/submit.sh scripts/paper/spr_sensitivity.sh
#   bash scripts/paper/spr_sensitivity.sh list      # variants and their array indices, no run
#   bash scripts/paper/spr_sensitivity.sh collect   # summary.csv from what has finished
#
# The array range must cover the variants: 1 + #STRENGTHS + #L0_DX tasks (default 0-4). A task
# index past the list exits with an error. Without an array (plain sbatch, or bash on the
# workstation) the variants run one after the other.
# Resubmitting continues: SVEs already in a variant's results.csv are skipped.
# Needs the 576 px ensemble on the cluster (output/ is not in git):
#   output/paper/spr_active_learning_576/{ensemble,reduced}.npz
# Measured for the base on one GPU: about 2 min cure + 3-4 min fracture per SVE, so a variant
# with 8 SVEs, cured and uncured, takes about 1.5 h. l0 = 3 dx is not measured.
# Status 2026-12-20 (summary.csv, 29 of 80 rows), the paper text uses only these so far:
#   l0_6dx  complete (8 SVEs, cured and uncured)
#   si50    8 cured, 1 uncured
#   base    3 cured (25, 352, 190), si40 1 cured (25)
#   l0_3dx  NOT FINISHED, no rows. The paper states the l0 sensitivity from l0_6dx alone.
# Open: finish l0_3dx and the base on all 8 SVEs (resubmit, then "collect"), then add the
# l0 = 3 dx result and the ranking over the 8 SVEs to the sensitivity paragraph of the paper.
# "hwloc_set_cpubind() failed" in the log is harmless; BIND=1 slurm/submit.sh ... avoids it.
#SBATCH --job-name=fftjax_sens
#SBATCH --array=0-4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=out/fftjax_sens_%A_%a.log

set -euo pipefail

BASE=${BASE:-configs/simulation/spr_simulate.yaml}
OUT=${OUT:-output/paper/spr_sensitivity}
STRENGTHS=${STRENGTHS:-"40 50"}     # MPa, shell strength (base 43)
L0_DX=${L0_DX:-"3 6"}               # voxels (base 4); below 3 the AT2 profile is not resolved
TIE_SHELL=${TIE_SHELL:-1}           # 1: shell thickness = l0, 0: base thickness
CURE=${CURE:-"1 0"}                 # 1: with cure residual stress, 0: without; both by default
# SVEs of the 576 px pool: the two windows of the paper figures (25, 352), then six by
# farthest-point sampling in the min-max normalized (PC1, PC2, phi) of reduced.npz.
# They span phi = 0.19 to 0.73 and PC1 = -0.24 to 1.71.
SVES=${SVES:-"25 352 190 394 396 148 655 259"}

variants=(base)
for s in $STRENGTHS; do variants+=("si$s"); done
for n in $L0_DX; do variants+=("l0_${n}dx"); done

mode=${1:-run}
if [[ $mode == list ]]; then
    for i in "${!variants[@]}"; do echo "$i  ${variants[$i]}"; done
    exit 0
fi

if [[ -n ${SLURM_SUBMIT_DIR:-} ]]; then
    source "$SLURM_SUBMIT_DIR/slurm/setup.sh"
    export JAX_PLATFORMS=${JAX_PLATFORMS:-cuda}
else
    cd "$(dirname "${BASH_SOURCE[0]}")/../.."      # workstation: repo root, current python
fi

# summary.csv over all variants found under OUT (also written after every variant).
collect() {
    python - "$OUT" <<'PY'
import csv, sys
from pathlib import Path

import numpy as np
import yaml

out = Path(sys.argv[1])
rows = []
for cfg_path in sorted(out.glob("*/config.yaml")):
    cfg = yaml.safe_load(open(cfg_path))
    f, v = cfg["fracture"], cfg["sensitivity"]
    red = Path(cfg["ensemble"]).with_name("reduced.npz")
    scores = np.load(red)["scores"] if red.is_file() else None
    for case in ("cure", "nocure"):
        res = cfg_path.parent / case / "results.csv"
        if not res.is_file():
            continue
        for r in csv.DictReader(open(res)):
            k = int(r["index"])
            rows.append({
                "variant": cfg_path.parent.name, "shell_strength": v["shell_strength"],
                "l0_dx": v["l0_dx"], "l0_um": 1e3 * float(f["l0"]),
                "shell_um": cfg["geometry"]["interphase_um"], "cure": int(case == "cure"),
                "index": k, "phi": f"{float(r['phi']):.4f}",
                "PC1": "" if scores is None else f"{scores[k, 0]:.4f}",
                "PC2": "" if scores is None else f"{scores[k, 1]:.4f}",
                "E22": f"{float(r['E22']):.1f}", "eps_f": f"{float(r['eps_f']):.6f}",
                "sigma_f": f"{float(r['sigma_f']):.2f}", "d_max_0": r.get("d_max_0", ""),
                "converged": r["fracture_converged"], "peak_interior": r.get("peak_interior", ""),
            })
if not rows:
    sys.exit(f"no results under {out}")
with open(out / "summary.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"{out / 'summary.csv'}: {len(rows)} runs of {len({r['variant'] for r in rows})} variants")
PY
}

if [[ $mode == collect ]]; then collect; exit 0; fi
[[ $mode == run ]] || { echo "usage: $0 [run|list|collect]" >&2; exit 1; }

ensemble=$(python - "$BASE" <<'PY'
import sys, yaml
print(yaml.safe_load(open(sys.argv[1]))["ensemble"])
PY
)
for f in "$ensemble" "$(dirname "$ensemble")/reduced.npz"; do
    [[ -f $f ]] || { echo "Missing $f -- copy it from the workstation" >&2; exit 1; }
done

# The variant's config, written to OUT/<variant>/config.yaml (spr_simulate.py keeps it there).
write_config() {
    python - "$BASE" "$OUT" "$1" "$TIE_SHELL" <<'PY'
import re, sys
from pathlib import Path

import yaml

base, out, name, tie = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4] == "1"
cfg = yaml.safe_load(open(base))
g, f = cfg["geometry"], cfg["fracture"]
matrix, fiber, shell = f["materials"]
if "l0" not in f or "strength" not in shell or shell.get("name") != "interphase":
    sys.exit(f"{base}: expected fracture.l0 and an interphase material with a strength")

dx = 1e-3 * float(g["window_um"]) * int(g.get("coarsen", 1)) / 576     # mm
l0_dx = round(float(f["l0"]) / dx, 3)                                   # base: 4
if m := re.fullmatch(r"si(\d+(?:\.\d+)?)", name):
    shell["strength"] = float(m[1])
elif m := re.fullmatch(r"l0_(\d+(?:\.\d+)?)dx", name):
    scale = float(m[1]) / l0_dx
    f["l0"] = float(f["l0"]) * scale            # scaled from the base value, not N * dx,
    if tie:                                     # so the base rounding (5.84e-4) is kept
        g["interphase_um"] = round(float(g["interphase_um"]) * scale, 6)
    l0_dx = float(m[1])
elif name != "base":
    sys.exit(f"unknown variant {name}")

# Fiber Gc = Gc_eff of the shell (AT2 strength at l0), as spr_simulate.py derives the shell's.
fiber["Gc"] = float(f"{3.0 * f['l0'] * (16.0 * float(shell['strength']) / 9.0) ** 2 / float(shell['E']):.4g}")
cfg["sensitivity"] = {"variant": name, "shell_strength": float(shell["strength"]), "l0_dx": l0_dx,
                      "base": base}
cfg["output"] = str(out / name)

path = out / name / "config.yaml"
path.parent.mkdir(parents=True, exist_ok=True)
head = (f"# Written by scripts/paper/spr_sensitivity.sh: variant {name} of {base}.\n"
        f"# shell strength {shell['strength']} MPa, l0 = {1e3 * f['l0']:.4g} um ({l0_dx:g} dx), "
        f"shell {g['interphase_um']} um, fiber Gc = shell Gc = {fiber['Gc']} N/mm.\n")
path.write_text(head + yaml.safe_dump(cfg, sort_keys=False))
print(head, end="")
PY
}

run_variant() {
    local name=$1 dir="$OUT/$1" c flag
    write_config "$name"
    [[ ${DRY:-0} == 1 ]] && return 0
    for c in $CURE; do
        if [[ $c == 1 ]]; then flag=--cure; else flag=--no-cure; fi
        echo "===== sensitivity: $name  $flag  SVEs $SVES  -> $dir ====="
        t0=$SECONDS
        # shellcheck disable=SC2086   # SVES is a list
        python -u scripts/paper/spr_simulate.py "$dir/config.yaml" $flag --indices $SVES \
            --output "$dir" --log-level increment 2>&1 | tee -a "$dir/run${flag#-}.log"
        echo "wall: $((SECONDS - t0)) s"
        grep -h "Devices\|fracture:" "$dir/run${flag#-}.log" || true
    done
}

if [[ -n ${SLURM_ARRAY_TASK_ID:-} ]]; then
    i=$SLURM_ARRAY_TASK_ID
    (( i < ${#variants[@]} )) || { echo "array task $i: only ${#variants[@]} variants (${variants[*]})" >&2; exit 1; }
    run_variant "${variants[$i]}"
else
    for v in "${variants[@]}"; do run_variant "$v"; done
fi
[[ ${DRY:-0} == 1 ]] || collect || true
