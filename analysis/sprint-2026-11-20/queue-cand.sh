#!/usr/bin/env bash
# Runs on the box: candidate c1 = risk head as a score penalty + no loss tolerance + more weight on the policy,
# against the version on the ladder (v2) and against Misty, as soon as the running matches free the cores.
set -euo pipefail
cd ~/fow/repo
CAND="python -m sprint.bot.hybrid_bot --checkpoint $HOME/fow/runs/box-v3-risk-128x10/ckpt-best.pt --seed {seed} --variety 6 --option risk_rule=2 --option risk_strength=1 --option loss_tolerance=0 --option prior_bonus=0.15"
LIVE="python -m sprint.bot.hybrid_bot --checkpoint $HOME/fow/runs/box-v2-128x10/ckpt-best.pt --seed {seed} --variety 6"
MISTY="$HOME/fow/opponents/misty/.venv/bin/python -m sprint.opponents.misty_bot --seed {seed}"
while ! grep -q "^exit=" ~/fow/runs/logs/arena-box-v3-expo3-vs-1.log; do sleep 10; done
FOW_WORKERS=26 bash sprint/box/match.sh cand-c1-vs-live-v2 30000 200 "$CAND" "$LIVE"
while ! grep -q "^exit=" ~/fow/runs/logs/arena-box-v3-caution025-vs-0.log; do sleep 10; done
FOW_WORKERS=20 bash sprint/box/match.sh misty-cand-c1-vs-misty16 62000 100 "$CAND" "$MISTY"
