#!/bin/bash
# Run on the box inside tmux: match runs of the engine adviser, one after the other, same seeds as
# the sparring baseline v10-s06 of 2026-12-01 (37.6% +- 1.3% of 1200).
#   chain.sh SIGHT NAME=OPTIONS [NAME=OPTIONS ...]
#   e.g. chain.sh 0.06 e1=engine=1,engine_veto=0.05     against the partner that sees the truth before 6% of its moves
#        chain.sh 0 e1=engine=1,engine_veto=0.05        against plain v10 (to be read against 50%)
# The run is called NAME-s06 / NAME-s00.  PAIRS (600) and WORKERS (40) from the environment.
set -uo pipefail
SIGHT="${1:?usage: chain.sh SIGHT NAME=OPTIONS ...}"; shift
P="$HOME/fow-sprint/runs/analysis/spar-2026-11-22/spar.py"; L="$HOME/fow-sprint/runs/logs"; G="guide.weight_strength=0"
TAG="s$(python3 -c "print('%02d' % round(100 * $SIGHT))")"
cd "$HOME/fow-sprint/repo" || exit 1
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 WORKERS="${WORKERS:-40}" SCALE=0.2
for item in "$@"; do
  name="${item%%=*}"; options="${item#*=}"
  [ "$options" = "-" ] && options="" || options=",$options"
  ../.venv/bin/python "$P" "$name-$TAG" "${PAIRS:-600}" 800000 "$SIGHT" "$G$options" "$G" > "$L/spar-$name-$TAG.log" 2>&1
  echo "$(date -u +%H:%M:%SZ) $name-$TAG: $(tail -n 1 "$L/spar-$name-$TAG.log")" >> "$L/engine-chain.log"
done
