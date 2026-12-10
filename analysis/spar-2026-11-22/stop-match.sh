#!/bin/bash
# Stops one local arena match (the python process whose --out ends in /NAME), its pool workers and their bots.
# Unlike stop.sh it cannot catch a shell that merely mentions the name.
#   stop-match.sh NAME
for parent in $(pgrep -f "python -m sprint.arena.local .*--out [^ ]*/$1\$"); do
  workers=$(pgrep -P "$parent" | tr '\n' ' ')
  bots=""
  for w in $workers; do bots="$bots $(pgrep -P "$w" | tr '\n' ' ')"; done
  kill $parent $workers $bots 2>/dev/null
  echo "stopped match $1: $parent, workers $workers"
done
