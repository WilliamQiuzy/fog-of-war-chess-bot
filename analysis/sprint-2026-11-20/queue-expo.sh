#!/usr/bin/env bash
# Runs on the box: when the guidance match is over, test a heavier king-exposure weight in the evaluation.
set -euo pipefail
while ! grep -q "^exit=" ~/fow/runs/logs/arena-box-v3-guide06-vs-03.log; do sleep 10; done
cd ~/fow/repo
BASE="python -m sprint.bot.hybrid_bot --checkpoint $HOME/fow/runs/box-v3-risk-128x10/ckpt-best.pt --seed {seed} --variety 6"
FOW_WORKERS=26 bash sprint/box/match.sh box-v3-expo3-vs-1 28000 200 "$BASE --option exposure_scale=3" "$BASE"
