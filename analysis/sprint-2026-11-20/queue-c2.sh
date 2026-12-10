#!/usr/bin/env bash
# Runs on the box, once the exposure match is over:
#  - candidate c2 (risk head as a score penalty, no loss tolerance, more weight on the policy, gated caution)
#    against the version on the ladder;
#  - gated caution alone against the same bot without it, to see its effect in isolation.
set -euo pipefail
cd ~/fow/repo
NET3="$HOME/fow/runs/box-v3-risk-128x10/ckpt-best.pt"
BASE3="python -m sprint.bot.hybrid_bot --checkpoint $NET3 --seed {seed} --variety 6"
C2="$BASE3 --option risk_rule=2 --option risk_strength=1 --option loss_tolerance=0 --option prior_bonus=0.15 --option caution=0.12"
LIVE="python -m sprint.bot.hybrid_bot --checkpoint $HOME/fow/runs/box-v2-128x10/ckpt-best.pt --seed {seed} --variety 6"
while ! grep -q "^exit=" ~/fow/runs/logs/arena-box-v3-expo3-vs-1.log; do sleep 10; done
FOW_WORKERS=26 bash sprint/box/match.sh cand-c2-vs-live-v2 31000 200 "$C2" "$LIVE"
FOW_WORKERS=22 bash sprint/box/match.sh box-v3-caution012g-vs-0 32000 200 "$BASE3 --option caution=0.12" "$BASE3"
