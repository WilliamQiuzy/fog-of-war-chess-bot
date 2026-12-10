#!/usr/bin/env bash
# Runs on the box: eval-v3 (eval-v1's features plus "attacked only by unseen pieces" and "unseen attackers of
# the king's zone"; its own 58-feature library) against eval-v1, live network, 90+1.
set -euo pipefail
cd ~/fow/repo
LIVE="python -m sprint.bot.hybrid_bot --checkpoint $HOME/fow/runs/box-v2-128x10/ckpt-best.pt --seed {seed} --variety 6"
FOW_WORKERS=12 FOW_BASE=90 FOW_INCREMENT=1 bash sprint/box/match.sh evalv3-vs-evalv1-fast 42000 200 \
  "env FOW_SEARCH_LIBRARY=$HOME/fow/libs/f58/libfowsearch.so $LIVE --eval-weights $HOME/fow/runs/eval-v3/eval.json" \
  "$LIVE --eval-weights $HOME/fow/runs/eval-v1/eval.json"
