#!/usr/bin/env bash
# Runs on the box: start the new-network match as soon as the control match is over.
set -euo pipefail
while ! grep -q "^exit=" ~/fow/runs/logs/arena-box-null-mac-v1.log; do sleep 5; done
cd ~/fow/repo
A="python -m sprint.bot.hybrid_bot --checkpoint $HOME/fow/runs/box-v2-128x10/ckpt-best.pt --seed {seed} --variety 6"
B="python -m sprint.bot.hybrid_bot --checkpoint $HOME/fow/runs/mac-v1/ckpt-best.pt --seed {seed} --variety 6"
bash sprint/box/match.sh box-v2-128x10-vs-mac-v1 21000 200 "$A" "$B"
