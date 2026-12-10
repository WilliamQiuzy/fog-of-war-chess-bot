#!/bin/bash
# Run on the box (inside tmux): one fit of the evaluation net on the 62-feature ladder + self-play rows.
#   run-net.sh NAME GPU [eval_net arguments...]      e.g.  run-net.sh a 0 --hidden 256 --dense
# The net and its report go to ~/fow-sprint/runs/evalnet-NAME, the log to runs/logs/evalnet-NAME.log (last line exit=N).
set -uo pipefail
NAME="${1:?usage: run-net.sh NAME GPU [arguments]}"; GPU="${2:?gpu index}"; shift 2
ROOT="$HOME/fow-sprint"; DATA="${DATA:-$HOME/fow/data/positions-sp62}"
cd "$ROOT/repo" || exit 1
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=4
"$ROOT/.venv/bin/python" -m sprint.train.eval_net --data "$DATA" --teams "$DATA/teams.json" --leaderboard "$DATA/leaderboard.json" \
  --linear "${LINEAR:-$ROOT/runs/eval-v4/eval.json}" --out "$ROOT/runs/evalnet-$NAME" "$@" > "$ROOT/runs/logs/evalnet-$NAME.log" 2>&1
echo "exit=$?" >> "$ROOT/runs/logs/evalnet-$NAME.log"
