#!/bin/bash
# Run on the box inside tmux: wait for the labels, then the three fits and their offline tests.
#   box-fits.sh DATA STEPS      (DATA = the folder under ~/fow-sprint/data, its label log runs/logs/label-${DATA#truth-}.log)
# Fits: a (truth weight 2, lr 5e-4) and w8 (weight 8) side by side on the two GPUs, then fz (the head alone on
# the frozen trunk).  Then e1z + the check for each.  Progress in runs/logs/fits-chain.log, "chain done" at the end.
set -uo pipefail
DATA="${1:?usage: box-fits.sh DATA STEPS}"; STEPS="${2:?}"
R="$HOME/fow-sprint"; A="$R/runs/analysis/train-2026-12-04"; L="$R/runs/logs"; O="$R/runs/train-1204"; LOG="$L/fits-chain.log"
say() { echo "$(date -u +%H:%M:%SZ) $*" >> "$LOG"; }
until grep -q "^exit=" "$L/label-${DATA#truth-}.log"; do sleep 10; done
say "labels: $(tail -n 2 "$L/label-${DATA#truth-}.log" | tr '\n' ' ' | cut -c1-260)"
grep -q "^exit=0" "$L/label-${DATA#truth-}.log" || { say "labels failed; chain done"; exit 1; }
bash "$A/box-fit.sh" a 0 "$DATA" "$STEPS" --truth-weight 2 --lr 5e-4 &
bash "$A/box-fit.sh" w8 1 "$DATA" "$STEPS" --truth-weight 8 --lr 5e-4 &
wait
bash "$A/box-fit.sh" fz 0 "$DATA" "$STEPS" --freeze-trunk
for name in a w8 fz; do say "fit $name: $(grep "^best" "$L/fit-$name.log" | cut -c1-300) $(grep "^exit" "$L/fit-$name.log")"; done
cd "$R/repo" || exit 1
for name in a w8 fz; do
  [ -s "$R/runs/truth-$name/ckpt-best.pt" ] || { say "no checkpoint for $name"; continue; }
  bash "$A/box-e1z.sh" "$name" 92 > "$O/e1z-$name-marks.txt" 2>&1
  PYTHONPATH=. "$R/.venv/bin/python" "$A/e1z_check.py" "$R/runs/enginebelief/e1y" "$O/e1z-$name" > "$O/e1z-$name-check.txt" 2>&1
  say "e1z $name: $(tail -n 3 "$O/e1z-$name-marks.txt" | tr '\n' ' ' | cut -c1-300)"
done
say "chain done"
