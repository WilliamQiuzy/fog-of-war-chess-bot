#!/bin/bash
# Run on the box beside a run (in tmux): waits for training to end (FINAL) and for the judge to
# reach the last snapshot (a reading of an earlier one that is under way is finished first), then
# restarts the judge for that last reading with twice the games at once on all cores -- the same
# number of games a core as before, now that the actors have left theirs.
#   box-finish-b.sh NAME
set -uo pipefail
NAME="${1:?usage: box-finish-b.sh NAME}"
ROOT="$HOME/fow-sprint"; RUN="/dev/shm/rl/$NAME"; PY="$ROOT/.venv/bin/python"
LOG="$ROOT/runs/logs/judge-$NAME.log"
say() { echo "$(date -u +%H:%M:%S) $*"; }

while [ ! -e "$RUN/FINAL" ]; do sleep 5; done
FINAL="$(cat "$RUN/FINAL")"; LAST="${FINAL%.pt}"
say "training is over; last snapshot $FINAL; the judge is at: $(grep ' judging ' "$LOG" | tail -n 1)"
until grep ' judging ' "$LOG" | tail -n 1 | grep -q "$FINAL" || grep -q '^exit=' "$LOG"; do sleep 2; done
if grep -q "\"snapshot\": \"$FINAL\"" "$RUN/judge.jsonl" 2>/dev/null; then say "the last snapshot is already judged"; exit 0; fi
tmux kill-session -t "=judge-$NAME" 2>/dev/null
for _ in 1 2 3; do  # the judge's games: everything of ours still pinned to its cores
  for pid in $(pgrep -u "$USER" -f "sprint\.(rl\.judge|arena\.local|bot\.)"); do
    taskset -cp "$pid" 2>/dev/null | grep -q ": ${JUDGE_CPUS:-48-95}\$" && kill "$pid" 2>/dev/null
  done
  sleep 2
done
rm -rf "$RUN/judge/$LAST-greedy" "$RUN/judge/$LAST-greedy.log"
sleep 30  # the actors take up to half a minute to leave their cores
V10="$(cat "$RUN/judge-opponent.txt")"
printf -v JUDGE '%q ' env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$ROOT/repo" taskset -c 0-95 \
  "$PY" -m sprint.rl.judge --run "$RUN" --opponent "$V10" --workers 24 --modes greedy
tmux new-session -d -s "judge-$NAME-final" "cd $ROOT/repo && $JUDGE > $ROOT/runs/logs/judge-$NAME-final.log 2>&1; echo exit=\$? >> $ROOT/runs/logs/judge-$NAME-final.log"
say "the last reading of $FINAL is being played, 24 games at a time"
