#!/usr/bin/env bash
# Runs on the box, once the quick c3 match is over:
#  - c3 against the live bot again at the real time control (180+2), to confirm the quick result;
#  - c4 = c3 with the tuned evaluation (fit eval-v1) against the live bot at 90+1, to see whether the two gains add up.
set -euo pipefail
cd ~/fow/repo
NET3="$HOME/fow/runs/box-v3-risk-128x10/ckpt-best.pt"
C3="python -m sprint.bot.hybrid_bot --checkpoint $NET3 --seed {seed} --variety 6 --option risk_rule=2 --option risk_strength=1 --option loss_tolerance=0 --option prior_bonus=0.15"
LIVE="python -m sprint.bot.hybrid_bot --checkpoint $HOME/fow/runs/box-v2-128x10/ckpt-best.pt --seed {seed} --variety 6"
while ! grep -q "^exit=" ~/fow/runs/logs/arena-cand-c3-vs-live-v2-fast.log; do sleep 10; done
FOW_WORKERS=24 bash sprint/box/match.sh cand-c3-vs-live-v2 35000 200 "$C3" "$LIVE"
FOW_WORKERS=20 FOW_BASE=90 FOW_INCREMENT=1 bash sprint/box/match.sh cand-c4-vs-live-v2-fast 36000 200 \
  "$C3 --eval-weights $HOME/fow/runs/eval-v1/eval.json" "$LIVE"
