#!/bin/bash
# Run on the box: the offline test of one fit.  box-e1z.sh NAME [WORKERS=88]
# Network runs/truth-NAME/ckpt-best.pt on the decisions of runs/enginebelief/e1y; table in runs/train-1204/e1z-NAME-read.txt.
set -uo pipefail
NAME="${1:?usage: box-e1z.sh NAME [WORKERS]}"; WORKERS="${2:-88}"
R="$HOME/fow-sprint"; A="$R/runs/analysis/train-2026-12-04"; O="$R/runs/train-1204"
mkdir -p "$O"
cd "$R/repo" || exit 1
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 PATH="$R/.venv/bin:$PATH"
python "$A/e1z.py" "$R/runs/enginebelief/e1y" "$R/runs/truth-$NAME/ckpt-best.pt" "$O/e1z-$NAME" "$WORKERS" > "$O/e1z-$NAME.log" 2>&1 || { tail -n 5 "$O/e1z-$NAME.log"; exit 1; }
python "$A/e1z_read.py" "$R/runs/enginebelief/e1y" "$O/e1z-$NAME" > "$O/e1z-$NAME-read.txt" 2>&1
grep -A 4 "^=== the marks" "$O/e1z-$NAME-read.txt"
