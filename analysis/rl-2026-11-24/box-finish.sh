#!/bin/bash
# Run on the box beside a run (in tmux): waits for training to end (FINAL), then has the last
# snapshot's two readings played side by side -- greedy on the cores the actors leave free, sampled
# on the judge's own cores -- instead of one after the other.  A greedy reading of an earlier
# snapshot that the judge is in the middle of is allowed to finish first (it is the point the last
# snapshot is compared with); a sampled one is dropped.
#   box-finish.sh NAME [FREED_CPUS] [JUDGE_CPUS]
set -uo pipefail
NAME="${1:?usage: box-finish.sh NAME}"; FREED="${2:-0-47}"; OWN="${3:-48-95}"
ROOT="$HOME/fow-sprint"; RUN="/dev/shm/rl/$NAME"; HERE="$(cd "$(dirname "$0")" && pwd)"
LOG="$ROOT/runs/logs/judge-$NAME.log"
say() { echo "$(date -u +%H:%M:%S) $*"; }

stop_judge() {  # the first judge and everything it started: all of them are pinned to its cores
  tmux kill-session -t "=judge-$NAME" 2>/dev/null
  for _ in 1 2 3; do
    for pid in $(pgrep -u "$USER" -f "sprint\.(rl\.judge|arena\.local|bot\.)"); do
      taskset -cp "$pid" 2>/dev/null | grep -q ": $OWN\$" && kill "$pid" 2>/dev/null
    done
    sleep 2
  done
}

while [ ! -e "$RUN/FINAL" ]; do sleep 5; done
FINAL="$(cat "$RUN/FINAL")"; LAST="${FINAL%.pt}"
say "training is over; last snapshot $FINAL"
current="$(grep ' judging ' "$LOG" | tail -n 1)"
say "the judge is at: $current"
waiting=0
case "$current" in
  *"$FINAL"*|*"(sampled)"*|"") stop_judge; rm -rf "$RUN/judge/$LAST-greedy" "$RUN/judge/$LAST-sampled"; say "stopped the judge" ;;
  *) waiting=1 ;;
esac
sleep 40  # the actors take up to half a minute to leave their cores
"$HERE/box-final.sh" "$NAME" greedy "$FREED" greedy
if [ "$waiting" = 1 ]; then
  until grep ' judging ' "$LOG" | tail -n 1 | grep -q -e "(sampled)" -e "$FINAL"; do sleep 2; done
  say "the judge finished its greedy reading: $(grep -v ' judging ' "$LOG" | tail -n 1)"
  stop_judge
  rm -rf "$RUN/judge/$LAST-sampled"
fi
"$HERE/box-final.sh" "$NAME" sampled "$OWN" sampled
say "both readings of $FINAL are being played"
