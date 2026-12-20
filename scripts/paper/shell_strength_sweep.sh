#!/bin/bash
# Shell (interphase) strength sweep on one window, without and with cure, in the current
# GPU session (srun, venv active). Per strength: the trial config with the shell strength
# and fiber Gc = shell Gc (AT2: Gc = 3 l0 (16 s / 9)^2 / E) changed, run into its own folder.
#   bash scripts/paper/shell_strength_sweep.sh                 # 35 40 43 50 MPa, window 352
#   STRENGTHS="43" INDEX=25 bash scripts/paper/shell_strength_sweep.sh
set -euo pipefail
STRENGTHS=${STRENGTHS:-35 40 43 50}
INDEX=${INDEX:-352}
BASE=configs/simulation/spr_simulate_interphase.yaml
ROOT=output/paper/simulate_fracture/shell_sweep

for s in $STRENGTHS; do
    gc=$(awk -v s="$s" 'BEGIN { printf "%.4g", 3 * 5.84e-4 * (16 * s / 9)^2 / 2890 }')
    out=$ROOT/shell_$s
    mkdir -p "$out"
    cfg=$out/config.yaml
    sed -e "s|^      strength: 75.0 .*|      strength: $s          # sweep: shell strength|" \
        -e "s|^      Gc: 0.01078 .*|      Gc: $gc          # sweep: = shell Gc|" \
        -e "s|^output: .*|output: $out|" "$BASE" > "$cfg"
    grep -q "strength: $s " "$cfg" && grep -q "Gc: $gc " "$cfg" || { echo "sed did not match in $cfg" >&2; exit 1; }
    for cure in --no-cure --cure; do
        echo "===== shell $s MPa (fiber Gc $gc)  window $INDEX  $cure ====="
        python -u scripts/paper/spr_simulate.py "$cfg" $cure --indices "$INDEX" 2>&1 | tee -a "$out/run.log"
    done
done

echo; echo "shell_MPa  cure   eps_f      sigma_f  E22"
for s in $STRENGTHS; do
    for c in nocure cure; do
        f=$ROOT/shell_$s/$c/results.csv
        [[ -f $f ]] && python - "$f" "$s" "$c" "$INDEX" <<'PY'
import csv, sys
f, s, c, k = sys.argv[1:]
for r in csv.DictReader(open(f)):
    if r["index"] == k:
        print(f"{s:>9}  {c:<6} {float(r['eps_f']):.4%}  {float(r['sigma_f']):7.1f}  {float(r['E22']):.0f}")
PY
    done
done
