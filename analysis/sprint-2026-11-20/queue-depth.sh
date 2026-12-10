#!/usr/bin/env bash
# Runs on the box, once the c4 match is over.  On arena hardware the search finishes depth 2 on its 2000
# particles and then often has time left that it cannot use.  Two ways to go deeper, each against the
# same bot without it (live network + tuned evaluation eval-v1), 90+1:
#  - use a depth that was cut short for the particles it finished (mix_partial_depth) and always start it;
#  - search 600 particles instead of 2000.
set -euo pipefail
cd ~/fow/repo
BASE="python -m sprint.bot.hybrid_bot --checkpoint $HOME/fow/runs/box-v2-128x10/ckpt-best.pt --seed {seed} --variety 6 --eval-weights $HOME/fow/runs/eval-v1/eval.json"
while ! grep -q "^exit=" ~/fow/runs/logs/arena-cand-c4-vs-live-v2-fast.log; do sleep 10; done
FOW_WORKERS=12 FOW_BASE=90 FOW_INCREMENT=1 bash sprint/box/match.sh mix-vs-base-fast 40000 200 \
  "$BASE --option mix_partial_depth=1 --option start_fraction=0" "$BASE"
while ! grep -q "^exit=" ~/fow/runs/logs/arena-evalv2-vs-evalv1-fast.log; do sleep 10; done
FOW_WORKERS=12 FOW_BASE=90 FOW_INCREMENT=1 bash sprint/box/match.sh msp600-vs-base-fast 41000 200 \
  "$BASE --option max_search_particles=600" "$BASE"
