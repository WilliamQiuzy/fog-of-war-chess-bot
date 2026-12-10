#!/usr/bin/env bash
# Runs on the box, once the network with the hang head is trained: that network with the
# material-at-risk rule on (hang_strength 1) against the same network with it off, 90+1.
# Both use the default library of that moment and the hand-written evaluation.
set -euo pipefail
cd ~/fow/repo
while ! grep -q "^exit=" ~/fow/runs/logs/train-box-v4-hang-128x10.log; do sleep 10; done
NET4="$HOME/fow/runs/box-v4-hang-128x10/ckpt-best.pt"
BASE4="python -m sprint.bot.hybrid_bot --checkpoint $NET4 --seed {seed} --variety 6"
FOW_WORKERS=12 FOW_BASE=90 FOW_INCREMENT=1 bash sprint/box/match.sh hang1-vs-hang0-fast 39000 200 \
  "$BASE4 --option hang_strength=1" "$BASE4"
