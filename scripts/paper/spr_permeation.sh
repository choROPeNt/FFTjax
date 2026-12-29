#!/bin/bash
# Cure -> transverse fracture -> damage-dependent permeation of the paper's example windows.
# One Slurm array task per case (0: with cure, 1: without), one GPU each:
#
# 1. Fracture (scripts/paper/spr_simulate.py, FRACTURE=1): the paper setup BASE with
#    fields.write_every = 1, so EVERY increment is stored (the paper runs kept every 10th),
#    and fracture.stop_ratio = STOP_RATIO.
#    Written to RUN/<cure|nocure>/sve_<index>/. SVEs already in results.csv are skipped.
#    FRACTURE=0 skips this step and takes the fracture.h5 that RUN already holds.
# 2. Permeation (scripts/paper/spr_permeation.py) on the stored increments, three sweeps:
#    - load state: from the undamaged cell over the peak to the failed cell. Every EVERY-th
#      increment up to the peak, the peak, every EVERY_POST-th after it and the last.
#      With the cure the first increment already carries the damage of the residual stress.
#    - crack contrast P_cr / P_m: CONTRASTS solved directly, EXTRAPOLATE from the
#      crack-network conductance (CG stalls past ~1e4, see spr_permeation.py).
#    - crack threshold d_cr of the indicator h(d): every value in D_CR, one after the other.
#    - boundary conditions: periodic (MIRROR empty) or the cell mirrored along MIRROR
#      (x, y or xy; y is the flow direction normal to the load), see spr_permeation.py.
#      Mirrored runs are named mirror<axes>_dcr<NNN> and stand next to the periodic ones.
#    Next to each fracture.h5:
#      permeation_dcr<NNN>.csv   per increment and contrast: eps_xx, sigma_xx, P_ij / P_m, ...
#      permeation_dcr<NNN>.h5    pressure, flux, crack indicator and damage at field_contrast
#    and RUN/permeation/dcr<NNN>.yaml (the config used). "collect" merges all csv into
#    RUN/permeation/summary.csv.
#
#   slurm/submit.sh scripts/paper/spr_permeation.sh                       # both cases, all steps
#   slurm/submit.sh --array=0 scripts/paper/spr_permeation.sh             # only with cure
#   FRACTURE=0 RUN=output/paper/simulate_fracture/shell_sweep/shell_43 \
#       slurm/submit.sh scripts/paper/spr_permeation.sh                   # permeation on an old run
#   FRACTURE=0 MIRROR=y slurm/submit.sh scripts/paper/spr_permeation.sh   # mirrored, stored fracture
#   D_CR="0.5" EVERY=1 EVERY_POST=1 slurm/submit.sh scripts/paper/spr_permeation.sh
#   bash scripts/paper/spr_permeation.sh collect   # summary.csv from what has finished
#   DRY=1 bash scripts/paper/spr_permeation.sh     # write the configs, list the steps, no solve
#
# Without an array (plain sbatch, or bash on the workstation) the cases in CURE run one
# after the other. Resubmitting continues the fracture step; a permeation rerun overwrites
# the outputs of the same d_cr.
# Needs the overlapping 576 px ensemble and its setup on the cluster (output/ is not in git):
#   output/paper/spr_active_learning_576_overlap/ensemble.npz
#   output/paper/spr_al_overlap/spr_simulate_overlap.yaml
# The examples of the earlier non-overlapping pool (windows 25 and 352):
#   BASE=configs/simulation/spr_simulate.yaml RUN=output/paper/spr_examples SVES="25 352"
# Paper setup (BASE): P_fiber = 1e-3 P_m (0 is singular), d_cr = 0.5. The manuscript table
# states d_cr = 0.9, hence both by default.
# Cost, estimated, not measured on the GPU: fracture about 2 min cure + 3-4 min per SVE.
# Permeation on 8 CPU cores at 576^2 took 75 s to 7 min per cracked increment with 2 direct
# contrasts; with ~170 increments per run, EVERY and EVERY_POST set how many are solved.
# Disk: every increment of the 8 runs is about 60 GB.
#SBATCH --job-name=fftjax_perm
#SBATCH --array=0-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=out/fftjax_perm_%A_%a.log

set -euo pipefail

BASE=${BASE:-output/paper/spr_al_overlap/spr_simulate_overlap.yaml}   # setup of the overlapping pool
RUN=${RUN:-output/paper/spr_examples_nominal-pool_center}   # fracture and permeation results
STOP_RATIO=${STOP_RATIO:-0.1}       # fracture stops once <sigma_xx> < STOP_RATIO * peak
FRACTURE=${FRACTURE:-1}             # 1: run cure + fracture first, 0: RUN holds them already
PERMEATION=${PERMEATION:-1}         # 0: stop after the fracture step
SVES=${SVES:-"188 769 1558 1738"}   # the example windows of the paper: nominal phi of each laminate
                                    # (0.409, 0.493, 0.594) and the pool mean (0.586)
CURE=${CURE:-"1 0"}                 # 1: with cure, 0: without; one array task each
D_CR=${D_CR:-"0.5 0.9"}             # crack threshold of h(d)
CONTRASTS=${CONTRASTS:-"1e1 1e2 1e3 1e4"}          # P_cr / P_m, direct solves
EXTRAPOLATE=${EXTRAPOLATE:-"1e6 1e8 1e9 1e10"}     # P_cr / P_m, extrapolated
DIRECTIONS=${DIRECTIONS:-xyz}       # gradient directions solved; "y" alone halves the cost
MIRROR=${MIRROR:-}                  # "", x, y or xy: mirror the cell along these axes
EVERY=${EVERY:-5}                   # every n-th stored increment up to the peak
EVERY_POST=${EVERY_POST:-2}         # every n-th after the peak

cases=($CURE)
mode=${1:-run}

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
for path in sorted(run.glob("*cure/sve_*/permeation_*dcr*.csv")):
    tag = re.fullmatch(r"permeation_((?:mirror([xy]+)_)?dcr(\d+))", path.stem)
    if not tag:
        continue
    head = {"variant": tag[1], "mirror": tag[2] or "", "d_cr": int(tag[3]) / 100,
            "cure": int(path.parts[-3] == "cure"),
            "index": int(path.parent.name.split("_")[1])}
    rows += [{**head, **r} for r in csv.DictReader(open(path))]
if not rows:
    sys.exit(f"no permeation_*dcr*.csv under {run}")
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
[[ $mode == run ]] || { echo "usage: $0 [run|collect]" >&2; exit 1; }

# Fracture config: BASE with every increment stored and output = RUN. Written once
# (mv is atomic: both array tasks may get here at the same time).
fracture_config() {
    mkdir -p "$RUN"
    python - "$BASE" "$RUN" "$STOP_RATIO" <<'PY'
import os, sys
from pathlib import Path

import yaml

base, run = sys.argv[1], Path(sys.argv[2])
cfg = yaml.safe_load(open(base))
cfg.setdefault("fields", {})["write_every"] = 1
cfg["fracture"]["stop_ratio"] = float(sys.argv[3])
cfg["output"] = str(run)
tmp = run / f"config.yaml.{os.getpid()}"
tmp.write_text(f"# Written by scripts/paper/spr_permeation.sh: {base} with fields.write_every = 1, fracture.stop_ratio = {sys.argv[3]}.\n"
               + yaml.safe_dump(cfg, sort_keys=False))
tmp.replace(run / "config.yaml")
PY
}

run_fracture() {
    local flag=$1
    echo "===== fracture: $flag  SVEs $SVES  every increment stored  -> $RUN ====="
    [[ ${DRY:-0} == 1 ]] && return 0
    # shellcheck disable=SC2086   # SVES is a list
    python -u scripts/paper/spr_simulate.py "$RUN/config.yaml" $flag --indices $SVES \
        --output "$RUN" --log-level increment 2>&1 | tee -a "$RUN/run${flag#-}.log"
    grep -h "fracture:" "$RUN/run${flag#-}.log" || true
}

if [[ $FRACTURE == 1 ]]; then
    [[ -f $BASE ]] || { echo "Missing $BASE" >&2; exit 1; }
    fracture_config
fi
[[ -f $RUN/config.yaml ]] || { echo "Missing $RUN/config.yaml -- set RUN to the fracture run folder" >&2; exit 1; }

# The variant's config: RUN/config.yaml with the permeation block of this sweep and
# output = RUN (spr_permeation.py reads the fracture fields from <output>/<cure|nocure>).
write_config() {
    python - "$RUN" "$1" "$2" "$CONTRASTS" "$EXTRAPOLATE" "$MIRROR" "$DIRECTIONS" <<'PY'
import os, sys
from pathlib import Path

import yaml

run, name, d_cr = Path(sys.argv[1]), sys.argv[2], float(sys.argv[3])
cfg = yaml.safe_load(open(run / "config.yaml"))
p = cfg.setdefault("permeation", {})
p["d_cr"] = d_cr
p["contrasts"] = [float(c) for c in sys.argv[4].split()]
p["extrapolate"] = [float(c) for c in sys.argv[5].split()]
p["field_contrast"] = max(p["contrasts"])
p["mirror"] = sys.argv[6]
p["directions"] = sys.argv[7]
cfg["output"] = str(run)
path = run / "permeation" / f"{name}.yaml"
path.parent.mkdir(exist_ok=True)
head = (f"# Written by scripts/paper/spr_permeation.sh: variant {name} of {run / 'config.yaml'}.\n"
        f"# d_cr {d_cr:g}, direct {p['contrasts']}, extrapolated {p['extrapolate']}, "
        f"P_fiber {p.get('P_fiber', 1e-3):g}, mirror {p['mirror'] or '-'}.\n")
tmp = path.with_name(f"{name}.yaml.{os.getpid()}")
tmp.write_text(head + yaml.safe_dump(cfg, sort_keys=False))
tmp.replace(path)
print(head, end="")
PY
}

# One case: fracture (if asked for), then the permeation of every d_cr.
run_case() {
    local c=$1 case flag pflag d name idx h5
    if [[ $c == 1 ]]; then case=cure; flag=--cure; pflag=--cure; else case=nocure; flag=--no-cure; pflag=; fi
    [[ $FRACTURE == 1 ]] && run_fracture "$flag"
    [[ $PERMEATION == 1 ]] || return 0
    for d in $D_CR; do
        name="${MIRROR:+mirror${MIRROR}_}dcr$(printf '%03d' "$(awk -v d="$d" 'BEGIN{printf "%d", d*100+0.5}')")"
        write_config "$name" "$d"
        for idx in $SVES; do
            h5="$RUN/$case/sve_$(printf '%04d' "$idx")/fracture.h5"
            echo "===== permeation: $name  $case  SVE $idx  -> $(dirname "$h5") ====="
            [[ ${DRY:-0} == 1 ]] && continue
            if [[ ! -f $h5 ]]; then echo "!! missing $h5, skipped" >&2; continue; fi
            t0=$SECONDS
            # shellcheck disable=SC2086   # pflag is empty for nocure
            python -u scripts/paper/spr_permeation.py "$RUN/permeation/$name.yaml" $pflag \
                --indices "$idx" --every "$EVERY" --every-post "$EVERY_POST" --tag "$name" 2>&1 \
                | tee "$RUN/permeation/${name}_${case}_$idx.log"
            echo "wall: $((SECONDS - t0)) s"
        done
    done
}

if [[ -n ${SLURM_ARRAY_TASK_ID:-} ]]; then
    i=$SLURM_ARRAY_TASK_ID
    (( i < ${#cases[@]} )) || { echo "array task $i: only ${#cases[@]} cases (CURE=\"$CURE\")" >&2; exit 1; }
    run_case "${cases[$i]}"
else
    for c in "${cases[@]}"; do run_case "$c"; done
fi
[[ ${DRY:-0} == 1 || $PERMEATION != 1 ]] || collect || true
