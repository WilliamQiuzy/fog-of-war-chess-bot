#!/usr/bin/env bash
# Runs on the box: candidate c3 (c2 without caution) against the version on the ladder, at the
# quicker 90+1 time control for twice the games.
set -euo pipefail
cd ~/fow/repo
NET3="$HOME/fow/runs/box-v3-risk-128x10/ckpt-best.pt"
BASE3="python -m sprint.bot.hybrid_bot --checkpoint $NET3 --seed {seed} --variety 6"
C3="$BASE3 --option risk_rule=2 --option risk_strength=1 --option loss_tolerance=0 --option prior_bonus=0.15"
LIVE="python -m sprint.bot.hybrid_bot --checkpoint $HOME/fow/runs/box-v2-128x10/ckpt-best.pt --seed {seed} --variety 6"
FOW_WORKERS=36 FOW_BASE=90 FOW_INCREMENT=1 bash sprint/box/match.sh cand-c3-vs-live-v2-fast 33000 400 "$C3" "$LIVE"
