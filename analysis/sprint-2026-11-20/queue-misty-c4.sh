#!/usr/bin/env bash
# Runs on the box: candidate c4 (risk-head network, c3 options, tuned evaluation eval-v1) against Misty at 180+2.
# The live bot scored 118.5/200 against the same opponent.
set -euo pipefail
cd ~/fow/repo
NET3="$HOME/fow/runs/box-v3-risk-128x10/ckpt-best.pt"
C4="python -m sprint.bot.hybrid_bot --checkpoint $NET3 --seed {seed} --variety 6 --option risk_rule=2 --option risk_strength=1 --option loss_tolerance=0 --option prior_bonus=0.15 --eval-weights $HOME/fow/runs/eval-v1/eval.json"
MISTY="$HOME/fow/opponents/misty/.venv/bin/python -m sprint.opponents.misty_bot --seed {seed}"
FOW_WORKERS=14 bash sprint/box/match.sh misty-c4-vs-misty16 63000 100 "$C4" "$MISTY"
