#!/bin/bash
# Damage-dependent permeation (scripts/paper/spr_permeation.py) of the paper's example
# windows, on the fracture increments that spr_simulate.py already wrote: no fracture rerun.
# Reads RUN/<cure|nocure>/sve_<index>/fracture.h5 and RUN/config.yaml.
#
# Three sweeps in one job:
# - load state: every stored increment of the fracture run, from the undamaged cell over the
#   peak to the failed cell (EVERY=1; the fracture run stores every 10th increment and the
#   last). With the cure the first increment already carries the damage of the residual stress.
# - crack contrast P_cr / P_m: CONTRASTS solved directly, EXTRAPOLATE from the crack-network
#   conductance (CG stalls past ~1e4, see spr_permeation.py).
# - crack threshold d_cr of the indicator h(d): one Slurm array task per value in D_CR.
# Each task runs CURE x SVES and writes, next to the fracture.h5,
#   permeation_dcr<NNN>.csv   per increment and contrast: eps_xx, sigma_xx, P_ij / P_m, ...
#   permeation_dcr<NNN>.h5    pressure, flux, crack indicator and damage at field_contrast
# and RUN/permeation/dcr<NNN>.yaml (the config used). "collect" merges all of them into
# RUN/permeation/summary.csv.
#
#   slurm/submit.sh scripts/paper/spr_permeation.sh                       # d_cr 0.5 and 0.9
#   D_CR="0.5" slurm/submit.sh --array=0 scripts/paper/spr_permeation.sh
#   RUN=output/paper/spr_sensitivity/base slurm/submit.sh scripts/paper/spr_permeation.sh
#   bash scripts/paper/spr_permeation.sh list      # variants and their array indices, no run
#   bash scripts/paper/spr_permeation.sh collect   # summary.csv from what has finished
#   DRY=1 bash scripts/paper/spr_permeation.sh     # write the configs, check the inputs, no solve
#
# The array range must cover D_CR (default 0-1). Without an array the variants run one after
# the other. A rerun overwrites the outputs of the same d_cr.
# RUN must hold the fracture fields of SVES for every case in CURE; a missing fracture.h5
# is reported and skipped, the rest still runs.
# Paper setup (configs/simulation/spr_simulate.yaml): P_fiber = 1e-3 P_m (0 is singular),
# d_cr = 0.5. The manuscript table states d_cr = 0.9, hence both by default.
# Measured on 8 CPU cores at 576^2: about 75 s per cracked increment for 2 direct contrasts.
# On one GPU not measured.
#SBATCH --job-name=fftjax_perm
#SBATCH --array=0-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=out/fftjax_perm_%A_%a.log

set -euo pipefail

RUN=${RUN:-output/paper/simulate_fracture/shell_sweep/shell_43}   # the calibrated fracture run
SVES=${SVES:-"25 352"}              # the two example windows of the paper (phi 0.405, 0.570)
CURE=${CURE:-"1 0"}                 # 1: cure/ run, 0: nocure/ run
D_CR=${D_CR:-"0.5 0.9"}             # crack threshold of h(d), one array task each
CONTRASTS=${CONTRASTS:-"1e1 1e2 1e3 1e4"}          # P_cr / P_m, direct solves
EXTRAPOLATE=${EXTRAPOLATE:-"1e6 1e8 1e9 1e10"}     # P_cr / P_m, extrapolated
EVERY=${EVERY:-1}                   # every n-th stored increment before the peak (all after it)

variants=()
for d in $D_CR; do variants+=("dcr$(printf '%03d' "$(awk -v d="$d" 'BEGIN{printf "%d", d*100+0.5}')")"); done
dcr=($D_CR)

mode=${1:-run}
if [[ $mode == list ]]; then
    for i in "${!variants[@]}"; do echo "$i  ${variants[$i]}  d_cr ${dcr[$i]}"; done
    exit 0
fi

if [[ -n ${SLURM_SUBMIT_DIR:-} ]]; then
    source "$SLURM_SUBMIT_DIR/slurm/setup.sh"
    export JAX_PLATFORMS=${JAX_PLATFORMS:-cuda}
else
    cd "$(dirname "${BASH_SOURCE[0]}")/../.."      # workstation: repo root, current python
fi

# summary.csv: the rows of every permeation_dcr*.csv under RUN, with variant, d_cr, cure, index.
collect() {
    python - "$RUN" <<'PY'
import csv, re, sys
from pathlib import Path

run = Path(sys.argv[1])
rows = []
for path in sorted(run.glob("*cure/sve_*/permeation_dcr*.csv")):
    tag = re.fullmatch(r"permeation_(dcr(\d+))", path.stem)
    head = {"variant": tag[1], "d_cr": int(tag[2]) / 100, "cure": int(path.parts[-3] == "cure"),
            "index": int(path.parent.name.split("_")[1])}
    rows += [{**head, **r} for r in csv.DictReader(open(path))]
if not rows:
    sys.exit(f"no permeation_dcr*.csv under {run}")
out = run / "permeation" / "summary.csv"
out.parent.mkdir(exist_ok=True)
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
runs = {(r["variant"], r["cure"], r["index"]) for r in rows}
print(f"{out}: {len(rows)} rows of {len(runs)} runs, "
      f"{sum(r['converged'] != 'True' for r in rows)} not converged")
PY
}

if [[ $mode == collect ]]; then collect; exit 0; fi
[[ $mode == run ]] || { echo "usage: $0 [run|list|collect]" >&2; exit 1; }
[[ -f $RUN/config.yaml ]] || { echo "Missing $RUN/config.yaml -- set RUN to the fracture run folder" >&2; exit 1; }

# The variant's config: RUN/config.yaml with the permeation block of this sweep and
# output = RUN (spr_permeation.py reads the fracture fields from <output>/<cure|nocure>).
write_config() {
    python - "$RUN" "$1" "$2" "$CONTRASTS" "$EXTRAPOLATE" <<'PY'
import sys
from pathlib import Path

import yaml

run, name, d_cr = Path(sys.argv[1]), sys.argv[2], float(sys.argv[3])
cfg = yaml.safe_load(open(run / "config.yaml"))
p = cfg.setdefault("permeation", {})
p["d_cr"] = d_cr
p["contrasts"] = [float(c) for c in sys.argv[4].split()]
p["extrapolate"] = [float(c) for c in sys.argv[5].split()]
p["field_contrast"] = max(p["contrasts"])
cfg["output"] = str(run)
path = run / "permeation" / f"{name}.yaml"
path.parent.mkdir(exist_ok=True)
head = (f"# Written by scripts/paper/spr_permeation.sh: variant {name} of {run / 'config.yaml'}.\n"
        f"# d_cr {d_cr:g}, direct {p['contrasts']}, extrapolated {p['extrapolate']}, "
        f"P_fiber {p.get('P_fiber', 1e-3):g}.\n")
path.write_text(head + yaml.safe_dump(cfg, sort_keys=False))
print(head, end="")
PY
}

run_variant() {
    local name=$1 d=$2 c case flag idx
    write_config "$name" "$d"
    for c in $CURE; do
        if [[ $c == 1 ]]; then case=cure; flag=--cure; else case=nocure; flag=; fi
        for idx in $SVES; do
            h5="$RUN/$case/sve_$(printf '%04d' "$idx")/fracture.h5"
            if [[ ! -f $h5 ]]; then echo "!! missing $h5, skipped" >&2; continue; fi
            echo "===== permeation: $name  $case  SVE $idx  -> $(dirname "$h5") ====="
            [[ ${DRY:-0} == 1 ]] && continue
            t0=$SECONDS
            # shellcheck disable=SC2086   # flag is empty for nocure
            python -u scripts/paper/spr_permeation.py "$RUN/permeation/$name.yaml" $flag \
                --indices "$idx" --every "$EVERY" --tag "$name" 2>&1 | tee "$RUN/permeation/${name}_${case}_$idx.log"
            echo "wall: $((SECONDS - t0)) s"
        done
    done
}

if [[ -n ${SLURM_ARRAY_TASK_ID:-} ]]; then
    i=$SLURM_ARRAY_TASK_ID
    (( i < ${#variants[@]} )) || { echo "array task $i: only ${#variants[@]} variants (${variants[*]})" >&2; exit 1; }
    run_variant "${variants[$i]}" "${dcr[$i]}"
else
    for i in "${!variants[@]}"; do run_variant "${variants[$i]}" "${dcr[$i]}"; done
fi
[[ ${DRY:-0} == 1 ]] || collect
