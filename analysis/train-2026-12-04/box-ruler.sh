#!/bin/bash
# Run on the box inside tmux: truth labels for RECENT games, as a ruler of the field -- NOT a set to fit on (it
# holds our own games of the test period).  box-ruler.sh NAME SINCE GAMES MIN SHARD [WORKERS=96]
# Output ~/fow-sprint/data/truth-ruler-NAME, log runs/logs/label-ruler-NAME.log ending in exit=N.
set -uo pipefail
NAME="${1:?usage: box-ruler.sh NAME SINCE GAMES MIN SHARD [WORKERS]}"; SINCE="${2:?}"; GAMES="${3:?}"; MIN="${4:?}"; SHARD="${5:?}"; WORKERS="${6:-96}"
R="$HOME/fow-sprint"; A="$R/runs/analysis/train-2026-12-04"; L="$R/runs/logs"
cd "$R/repo" || exit 1
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 PATH="$R/.venv/bin:$PATH"
export TRUTH_GAMES="$GAMES" TRUTH_DEPTH=8 TRUTH_NODES=0 TRUTH_MIN="$MIN" TRUTH_UNTIL=2026-12-31 TRUTH_SINCE="$SINCE" TRUTH_SHARD="$SHARD"
unset TRUTH_TEST
python "$A/build_truth.py" "$R/data/replays" "$R/data/truth-ruler-$NAME" "$(ls "$R"/data/leaderboard-*.json | tail -n 1)" "$WORKERS" > "$L/label-ruler-$NAME.log" 2>&1
echo "exit=$?" >> "$L/label-ruler-$NAME.log"
