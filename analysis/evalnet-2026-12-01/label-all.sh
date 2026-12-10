#!/bin/bash
# Run on the box (inside tmux): Stockfish's scores for the 62-feature rows, cheapest first so that
# the first answers come early -- the static evaluation and a depth-6 search of every tenth row
# (for sf-ceiling.py), then depth 6 for every row (for the fit's second output).
#   label-all.sh [WORKERS=88]
# Logs under ~/fow-sprint/runs/logs/sf-*.log, each ending in exit=N; restartable (finished shards are skipped).
set -uo pipefail
WORKERS="${1:-88}"
ROOT="$HOME/fow-sprint"; DATA="$HOME/fow/data/positions-sp62"; HERE="$ROOT/runs/analysis/evalnet-2026-12-01"
SF="$(command -v stockfish || echo /usr/games/stockfish)"
label() {  # NAME DEPTH EVERY
  "$ROOT/.venv/bin/python" "$HERE/sf-label.py" "$DATA" "$HOME/fow/data/sf-sp62-$1" --depth "$2" --every "$3" \
    --workers "$WORKERS" --stockfish "$SF" > "$ROOT/runs/logs/sf-$1.log" 2>&1
  echo "exit=$?" >> "$ROOT/runs/logs/sf-$1.log"
}
label d0-e10 0 10
label d6-e10 6 10
label d6 6 1
