#!/bin/bash
# Run on the box when training is over: one more judge of the run for the given modes on the given
# cores (the same twelve games at a time as box-run.sh's judge), in tmux session judge-NAME-LANE.
#   box-final.sh NAME LANE CPUS MODE...
set -euo pipefail
NAME="${1:?usage: box-final.sh NAME LANE CPUS MODE...}"; LANE="${2:?lane}"; CPUS="${3:?cpus}"; shift 3
ROOT="$HOME/fow-sprint"
RUN="/dev/shm/rl/$NAME"
PY="$ROOT/.venv/bin/python"
V10="$(sed -n 's/^V10="\(.*\)"$/\1/p' "$(dirname "$0")/box-run.sh")"
OPTS="$(sed -n 's/^OPTS="\(.*\)"$/\1/p' "$(dirname "$0")/box-run.sh")"
V10="${V10//\$OPTS/$OPTS}"; V10="${V10//\$ROOT/$ROOT}"
printf -v JUDGE '%q ' env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$ROOT/repo" taskset -c "$CPUS" \
  "$PY" -m sprint.rl.judge --run "$RUN" --opponent "$V10" --workers "${JUDGE_WORKERS:-12}" --modes "$@"
LOG="$ROOT/runs/logs/judge-$NAME-$LANE.log"
tmux new-session -d -s "judge-$NAME-$LANE" "cd $ROOT/repo && $JUDGE > $LOG 2>&1; echo exit=\$? >> $LOG"
echo "started judge-$NAME-$LANE on $CPUS for $*; log $LOG"
