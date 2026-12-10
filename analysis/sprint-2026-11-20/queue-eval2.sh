#!/usr/bin/env bash
# Runs on the box, once the quick c3 match is over (replaces queue-c4.sh):
#  - the live bot with the tuned evaluation against the live bot at the real time control (180+2);
#  - c4 = c3 options + tuned evaluation against the live bot, 90+1: do the two gains add up?
#  - the 58-feature fit (eval-v2, its own library) against the 49-feature one (eval-v1), 90+1.
set -euo pipefail
cd ~/fow/repo
NET2="$HOME/fow/runs/box-v2-128x10/ckpt-best.pt"
NET3="$HOME/fow/runs/box-v3-risk-128x10/ckpt-best.pt"
LIVE="python -m sprint.bot.hybrid_bot --checkpoint $NET2 --seed {seed} --variety 6"
C3="python -m sprint.bot.hybrid_bot --checkpoint $NET3 --seed {seed} --variety 6 --option risk_rule=2 --option risk_strength=1 --option loss_tolerance=0 --option prior_bonus=0.15"
EVAL1="$HOME/fow/runs/eval-v1/eval.json"
while ! grep -q "^exit=" ~/fow/runs/logs/arena-cand-c3-vs-live-v2-fast.log; do sleep 10; done
FOW_WORKERS=24 bash sprint/box/match.sh evalv1-vs-live 37000 200 "$LIVE --eval-weights $EVAL1" "$LIVE"
FOW_WORKERS=12 FOW_BASE=90 FOW_INCREMENT=1 bash sprint/box/match.sh cand-c4-vs-live-v2-fast 36000 200 \
  "$C3 --eval-weights $EVAL1" "$LIVE"
FOW_WORKERS=12 FOW_BASE=90 FOW_INCREMENT=1 bash sprint/box/match.sh evalv2-vs-evalv1-fast 38000 200 \
  "env FOW_SEARCH_LIBRARY=$HOME/fow/libs/f58/libfowsearch.so $LIVE --eval-weights $HOME/fow/runs/eval-v2/eval.json" \
  "$LIVE --eval-weights $EVAL1"
