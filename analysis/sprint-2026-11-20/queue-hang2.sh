#!/usr/bin/env bash
# Runs on the box: the material-at-risk rule counted both ways (hang_rule 1) on top of the candidate
# (network with risk and hang heads, c3 options, tuned evaluation eval-v1) against the same bot
# without it; library k2 (current sources) on both sides, 90+1.
set -euo pipefail
cd ~/fow/repo
mkdir -p ~/fow/libs/k2
FOW_SEARCH_BUILD_DIR=$HOME/fow/libs/k2 CXX=g++-12 bash sprint/search/build.sh
K2="env FOW_SEARCH_LIBRARY=$HOME/fow/libs/k2/libfowsearch-popcnt.so"
C4V4="$K2 python -m sprint.bot.hybrid_bot --checkpoint $HOME/fow/runs/box-v4-hang-128x10/ckpt-best.pt --seed {seed} --variety 6 --option risk_rule=2 --option risk_strength=1 --option loss_tolerance=0 --option prior_bonus=0.15 --eval-weights $HOME/fow/runs/eval-v1/eval.json"
FOW_WORKERS=12 FOW_BASE=90 FOW_INCREMENT=1 bash sprint/box/match.sh hang2-vs-c4-fast 44000 200 \
  "$C4V4 --option hang_strength=1 --option hang_rule=1" "$C4V4"
