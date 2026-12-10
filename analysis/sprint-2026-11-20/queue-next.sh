#!/usr/bin/env bash
# Runs on the box; each match starts when the slot of an earlier one frees up.  All on the candidate
# (v3 network, c3 options, eval-v1) with library k2 (current sources, population-count copy) on both sides.
#  - wide: 5000 particles instead of 2000, with partial depths used, at the real 180+2 (does breadth pay
#    where depth does not?);
#  - prior03: prior_bonus 0.3 instead of 0.15, 90+1;
#  - risk2: risk_strength 2 instead of 1, 90+1.
set -euo pipefail
cd ~/fow/repo
K2="env FOW_SEARCH_LIBRARY=$HOME/fow/libs/k2/libfowsearch-popcnt.so"
HEAD="$K2 python -m sprint.bot.hybrid_bot --checkpoint $HOME/fow/runs/box-v3-risk-128x10/ckpt-best.pt --seed {seed} --variety 6 --eval-weights $HOME/fow/runs/eval-v1/eval.json --option risk_rule=2 --option loss_tolerance=0"
C4="$HEAD --option risk_strength=1 --option prior_bonus=0.15"
wait_for() { while ! grep -q "^exit=" ~/fow/runs/logs/arena-$1.log; do sleep 10; done; }
wait_for evalv3-vs-evalv1-fast
FOW_WORKERS=12 bash sprint/box/match.sh wide5000-vs-c4 45000 100 \
  "$C4 --option max_search_particles=5000 --option mix_partial_depth=1 --option start_fraction=0" "$C4"
wait_for fin6-vs-base-fast
FOW_WORKERS=12 FOW_BASE=90 FOW_INCREMENT=1 bash sprint/box/match.sh prior03-vs-c4-fast 46000 200 \
  "$HEAD --option risk_strength=1 --option prior_bonus=0.3" "$C4"
wait_for hang2-vs-c4-fast
FOW_WORKERS=12 FOW_BASE=90 FOW_INCREMENT=1 bash sprint/box/match.sh risk2-vs-c4-fast 47000 200 \
  "$HEAD --option risk_strength=2 --option prior_bonus=0.15" "$C4"
