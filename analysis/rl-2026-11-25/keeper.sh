#!/bin/bash
# Runs on the box for the whole session (in tmux): every five minutes copies each run in
# /dev/shm/rl to disk -- the resume state included, shards not -- and at the deadline (seconds
# since the epoch) makes a last copy and shuts the machine down, in case nobody came to stop it.
# Its tmux session also keeps a login session alive: the box wipes /dev/shm when the last one ends.
#   keeper.sh DEADLINE
DEADLINE="${1:?deadline}"; ROOT="$HOME/fow-sprint"
while true; do
  for run in /dev/shm/rl/*/; do
    [ -d "$run" ] || continue
    name="$(basename "$run")"
    mkdir -p "$ROOT/runs/rl-$name"
    rsync -a --exclude shards "$run" "$ROOT/runs/rl-$name/"
    cp "$ROOT/runs/logs/rl-$name.log" "$ROOT"/runs/logs/judge-"$name"*.log "$ROOT/runs/rl-$name/" 2>/dev/null
  done
  if [ "$(date +%s)" -ge "$DEADLINE" ]; then sync; sudo shutdown -h now; exit 0; fi
  sleep 300
done
