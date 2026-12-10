#!/usr/bin/env bash
# Runs on the box.  Does depth pay at all?  The candidate (v3 network, c3 options, eval-v1, library k2
# on both sides) against itself with less search, plus one more evaluation fit:
#  - md2: no deeper than 2 plies (90+1);
#  - half: half the time per move, at the real 180+2 (the candidate ends its games with ~140 s unused);
#  - evalv1h: the evaluation fitted with rows weighted towards stronger teams (half weight at 1850), 90+1;
#  - md3: no deeper than 3 plies (90+1).
set -euo pipefail
cd ~/fow/repo
K2="env FOW_SEARCH_LIBRARY=$HOME/fow/libs/k2/libfowsearch-popcnt.so"
BOT="$K2 python -m sprint.bot.hybrid_bot --checkpoint $HOME/fow/runs/box-v3-risk-128x10/ckpt-best.pt --seed {seed} --variety 6"
OPTS="--option risk_rule=2 --option loss_tolerance=0 --option risk_strength=1 --option prior_bonus=0.15"
EVAL="--eval-weights $HOME/fow/runs/eval-v1/eval.json"
C4="$BOT $EVAL $OPTS"
wait_for() { while ! grep -q "^exit=" ~/fow/runs/logs/arena-$1.log; do sleep 10; done; }
FOW_WORKERS=12 FOW_BASE=90 FOW_INCREMENT=1 bash sprint/box/match.sh md2-vs-c4-fast 48000 200 "$C4 --option max_depth=2" "$C4"
FOW_WORKERS=12 bash sprint/box/match.sh half-vs-c4 49000 100 "$C4 --budget-scale 0.5" "$C4"
(wait_for md2-vs-c4-fast
 FOW_WORKERS=12 FOW_BASE=90 FOW_INCREMENT=1 bash sprint/box/match.sh md3-vs-c4-fast 51000 200 "$C4 --option max_depth=3" "$C4") &
(wait_for half-vs-c4
 FOW_WORKERS=12 FOW_BASE=90 FOW_INCREMENT=1 bash sprint/box/match.sh evalv1h-vs-c4-fast 50000 200 \
   "$BOT --eval-weights $HOME/fow/runs/eval-v1h/eval.json $OPTS" "$C4") &
wait
