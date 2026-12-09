#!/usr/bin/env bash
# Run on the box. Starts one paired-colour match at the arena time control in its own
# tmux session and returns at once.
#   sprint/box/match.sh NAME SEED_BASE PAIRS "bot A command" "bot B command"
# Replays go to $FOW_ROOT/runs/arena/NAME and the log to $FOW_ROOT/runs/logs/arena-NAME.log;
# the log ends with "exit=N" when the match is over.  Give every match its own SEED_BASE.
# FOW_WORKERS (40) sets the number of games at once; FOW_BASE / FOW_INCREMENT (180 / 2) the
# time control, for quicker screening matches at e.g. 90 / 1.
set -euo pipefail

NAME="${1:?usage: match.sh NAME SEED_BASE PAIRS A_COMMAND B_COMMAND}"
SEED_BASE="${2:?seed base}"
PAIRS="${3:?pairs}"
A="${4:?bot A command}"
B="${5:?bot B command}"
ROOT="${FOW_ROOT:-$HOME/fow}"
WORKERS="${FOW_WORKERS:-40}"
BASE_SECONDS="${FOW_BASE:-180}"
INCREMENT_SECONDS="${FOW_INCREMENT:-2}"
LOG="$ROOT/runs/logs/arena-$NAME.log"

if [ -e "$ROOT/runs/arena/$NAME" ]; then
  echo "runs/arena/$NAME already exists; pick another name" >&2
  exit 2
fi
mkdir -p "$ROOT/runs/logs" "$ROOT/runs/arena"
printf -v RUN '%q ' "$ROOT/.venv/bin/python" -m sprint.arena.local --a "$A" --b "$B" --pairs "$PAIRS" \
  --base "$BASE_SECONDS" --increment "$INCREMENT_SECONDS" --workers "$WORKERS" --seed-base "$SEED_BASE" \
  --out "$ROOT/runs/arena/$NAME"
printf -v REPO '%q' "$ROOT/repo"
printf -v LOGQ '%q' "$LOG"
tmux new-session -d -s "arena-$NAME" "cd $REPO && $RUN > $LOGQ 2>&1; echo exit=\$? >> $LOGQ"
echo "started arena-$NAME ($PAIRS pairs, $WORKERS workers, $BASE_SECONDS+$INCREMENT_SECONDS) -> $LOG"
