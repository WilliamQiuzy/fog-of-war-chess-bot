#!/usr/bin/env bash
# Runs on the box (replaces queue-wave5; library k6).  c6 = candidate + aversion 2 + table and pruning + belief 60000.
#  after av4-b: c6 with a bonus for hidden attacks on pieces (stalk_strength 0.3) against c6, 90+1;
#  after c6-b:  c6 against Misty at 180+2 — c4 scored 72% there, the live bot 59%.
set -euo pipefail
cd ~/fow/repo
source ~/fow/runs/logs/c7env.sh
MISTY="$HOME/fow/opponents/misty/.venv/bin/python -m sprint.opponents.misty_bot --seed {seed}"
(wait_for av4-b; fast stalk03-b 74000 200 "$C6 --option stalk_strength=0.3" "$C6") &
(wait_for c6-b; WORKERS=14 real misty-c6-vs-misty16 73000 100 "${C6/ --book \{pair\}/}" "$MISTY") &
wait
