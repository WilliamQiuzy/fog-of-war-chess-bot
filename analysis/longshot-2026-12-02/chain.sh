#!/bin/bash
# Run on the box inside tmux: sparring runs one after the other against the partner that sees the
# true position before 6% of its moves (spar-2026-11-22/spar.py), same seeds as the baseline
# v10-s06 of 2026-12-01 (37.6% +- 1.3% of 1200).
#   chain.sh NAME=OPTIONS [NAME=OPTIONS ...]     e.g. u2=solve=1,solve_depth=0,solve_replies=2
# OPTIONS "-" plays the baseline again.  PAIRS (600) and WORKERS (40) from the environment.
set -uo pipefail
P="$HOME/fow-sprint/runs/analysis/spar-2026-11-22/spar.py"; L="$HOME/fow-sprint/runs/logs"; G="guide.weight_strength=0"
cd "$HOME/fow-sprint/repo" || exit 1
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 WORKERS="${WORKERS:-40}" SCALE=0.2
for item in "$@"; do
  name="${item%%=*}"; options="${item#*=}"
  [ "$options" = "-" ] && options="" || options=",$options"
  ../.venv/bin/python "$P" "$name-s06" "${PAIRS:-600}" 800000 0.06 "$G$options" "$G" > "$L/spar-$name-s06.log" 2>&1
  echo "$(date -u +%H:%M:%SZ) $name: $(tail -n 1 "$L/spar-$name-s06.log")" >> "$L/longshot-chain.log"
done
