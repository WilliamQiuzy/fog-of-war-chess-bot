#!/usr/bin/env bash
# Runs on the box (replaces queue-depth.sh).  Two ways to search deeper, each against the same bot
# without it (live network + tuned evaluation eval-v1, default library), 90+1:
#  - finalists=6: after depth 2, only the six best moves go deeper (library k1, which has the option);
#  - mix: use a depth that was cut short for the particles it finished, and always start it.
set -euo pipefail
cd ~/fow/repo
mkdir -p ~/fow/libs/k1
FOW_SEARCH_BUILD_DIR=$HOME/fow/libs/k1 CXX=g++-12 bash sprint/search/build.sh
BASE="python -m sprint.bot.hybrid_bot --checkpoint $HOME/fow/runs/box-v2-128x10/ckpt-best.pt --seed {seed} --variety 6 --eval-weights $HOME/fow/runs/eval-v1/eval.json"
K1="env FOW_SEARCH_LIBRARY=$HOME/fow/libs/k1/libfowsearch.so"
$K1 ~/fow/.venv/bin/python -m sprint.bot.hybrid_bot --checkpoint $HOME/fow/runs/box-v2-128x10/ckpt-best.pt \
  --eval-weights $HOME/fow/runs/eval-v1/eval.json --option finalists=6 --self-test
FOW_WORKERS=12 FOW_BASE=90 FOW_INCREMENT=1 bash sprint/box/match.sh fin6-vs-base-fast 43000 200 \
  "$K1 $BASE --option finalists=6" "$BASE"
while ! grep -q "^exit=" ~/fow/runs/logs/arena-cand-c4-vs-live-v2-fast.log; do sleep 10; done
FOW_WORKERS=12 FOW_BASE=90 FOW_INCREMENT=1 bash sprint/box/match.sh mix-vs-base-fast 40000 200 \
  "$BASE --option mix_partial_depth=1 --option start_fraction=0" "$BASE"
