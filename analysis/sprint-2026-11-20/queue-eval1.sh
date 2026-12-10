#!/usr/bin/env bash
# Runs on the box: the live bot with the tuned evaluation (fit eval-v1) against the live bot, 90+1.
set -euo pipefail
cd ~/fow/repo
LIVE="python -m sprint.bot.hybrid_bot --checkpoint $HOME/fow/runs/box-v2-128x10/ckpt-best.pt --seed {seed} --variety 6"
FOW_WORKERS=12 FOW_BASE=90 FOW_INCREMENT=1 bash sprint/box/match.sh evalv1-vs-live-fast 34000 100 \
  "$LIVE --eval-weights $HOME/fow/runs/eval-v1/eval.json" "$LIVE"
