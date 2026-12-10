#!/bin/bash
# Run on the box inside tmux: sparring runs one after the other against the partner that sees the
# true position before 6% of its moves (spar-2026-11-22/spar.py), same seeds as v10-s06.
#   spar-chain.sh NAME=OPTIONS [NAME=OPTIONS ...]     e.g. unaware0=unaware=0
set -uo pipefail
P="$HOME/fow-sprint/runs/analysis/spar-2026-11-22/spar.py"; L="$HOME/fow-sprint/runs/logs"; G="guide.weight_strength=0"
cd "$HOME/fow-sprint/repo" || exit 1
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 WORKERS="${WORKERS:-40}" SCALE=0.2
for item in "$@"; do
  name="${item%%=*}"; options="${item#*=}"
  ../.venv/bin/python "$P" "$name-s06" "${PAIRS:-600}" 800000 0.06 "$G,$options" "$G" > "$L/spar-$name-s06.log" 2>&1
done
