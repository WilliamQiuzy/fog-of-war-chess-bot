#!/bin/bash
# Run on the box inside tmux: sparring matches one after the other, the seeds of the earlier arms (800000).
#   chain2.sh SIGHT "B OPTIONS" NAME=A_OPTIONS [NAME=A_OPTIONS ...]
#   SIGHT 0.06: B is v10 seeing the truth before 6% of its moves (v12's own arm there: e1-s06, 43.5%);
#   SIGHT 0 with B = V12 (below): against the live bot itself, to be read against 50%.
#   Options as spar.py takes them, on top of guide.weight_strength=0; "-" for none; truth=1 / opp=1 need
#   TRUTH_NET / OPP_NET in the environment.  The run is NAME-s06 / NAME-s00.  PAIRS (600), WORKERS (40).
set -uo pipefail
SIGHT="${1:?usage: chain2.sh SIGHT B_OPTIONS NAME=OPTIONS ...}"; B="${2:?}"; shift 2
P="$HOME/fow-sprint/runs/analysis/spar-2026-11-22/spar.py"; L="$HOME/fow-sprint/runs/logs"; G="guide.weight_strength=0"
TAG="s$(python3 -c "print('%02d' % round(100 * $SIGHT))")"
[ "$B" = "-" ] && B="$G" || B="$G,$B"
cd "$HOME/fow-sprint/repo" || exit 1
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 WORKERS="${WORKERS:-40}" SCALE=0.2
for item in "$@"; do
  name="${item%%=*}"; options="${item#*=}"
  [ "$options" = "-" ] && options="" || options=",$options"
  ../.venv/bin/python "$P" "$name-$TAG" "${PAIRS:-600}" 800000 "$SIGHT" "$G$options" "$B" > "$L/spar-$name-$TAG.log" 2>&1
  echo "$(date -u +%H:%M:%SZ) $name-$TAG: $(tail -n 1 "$L/spar-$name-$TAG.log")" >> "$L/train-chain.log"
done
