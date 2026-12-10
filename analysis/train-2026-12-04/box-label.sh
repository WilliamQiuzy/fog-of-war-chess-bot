#!/bin/bash
# Run on the box inside tmux: the truth labels.  box-label.sh NAME DEPTH GAMES [WORKERS=88]
# Output ~/fow-sprint/data/truth-NAME (ds-*.npz with legal_truth), log runs/logs/label-NAME.log ending in exit=N.
set -uo pipefail
NAME="${1:?usage: box-label.sh NAME DEPTH GAMES [WORKERS]}"; DEPTH="${2:?}"; GAMES="${3:?}"; WORKERS="${4:-88}"
R="$HOME/fow-sprint"; A="$R/runs/analysis/train-2026-12-04"; L="$R/runs/logs"
cd "$R/repo" || exit 1
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 PATH="$R/.venv/bin:$PATH"
export TRUTH_GAMES="$GAMES" TRUTH_DEPTH="$DEPTH" TRUTH_NODES="${TRUTH_NODES:-0}" TRUTH_TEST="$R/data/ladder/games"
python "$A/build_truth.py" "$R/data/replays" "$R/data/truth-$NAME" "$(ls "$R"/data/leaderboard-*.json | tail -n 1)" "$WORKERS" > "$L/label-$NAME.log" 2>&1
echo "exit=$?" >> "$L/label-$NAME.log"
