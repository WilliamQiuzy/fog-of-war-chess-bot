#!/bin/bash
# Run on the box inside tmux: two unpacked, built uploads against each other as the arena runs
# them (their own run.sh, 180+2), paired colours.  For a candidate ZIP before it is uploaded.
#   box-pkg-match.sh NAME PAIRS SEED_BASE A_PACKAGE_DIR B_PACKAGE_DIR ["EXTRA for both, e.g. --book {pair}"]
# Replays in runs/arena-net/NAME, log runs/logs/arena-NAME.log (last line exit=N), scores in
# runs/logs/score-NAME.txt.  WORKERS [40] games at once.  Nothing here stops the box.
set -uo pipefail
NAME="${1:?usage: box-pkg-match.sh NAME PAIRS SEED_BASE A_DIR B_DIR [EXTRA]}"; PAIRS="${2:?pairs}"; SEED="${3:?seed base}"
A="${4:?package directory of A}"; B="${5:?package directory of B}"; EXTRA="${6:-}"
ROOT="$HOME/fow-sprint"; HERE="$ROOT/runs/analysis/evalnet-2026-12-01"; LOGS="$ROOT/runs/logs"; OUT="$ROOT/runs/arena-net/$NAME"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PATH="$ROOT/.venv/bin:$PATH"
if [ -e "$OUT" ]; then echo "$OUT exists" >&2; exit 2; fi
(cd "$ROOT/repo" && python -m sprint.arena.local --a "bash $A/run.sh --seed {seed} $EXTRA" --b "bash $B/run.sh --seed {seed} $EXTRA" \
    --pairs "$PAIRS" --base 180 --increment 2 --workers "${WORKERS:-40}" --seed-base "$SEED" --out "$OUT") > "$LOGS/arena-$NAME.log" 2>&1
echo "exit=$?" >> "$LOGS/arena-$NAME.log"
(cd "$ROOT/repo" && python "$ROOT/runs/analysis/rl-2026-11-25/match-health.py" "$OUT" && python "$HERE/match-score.py" "$OUT") \
  > "$LOGS/score-$NAME.txt" 2>&1
