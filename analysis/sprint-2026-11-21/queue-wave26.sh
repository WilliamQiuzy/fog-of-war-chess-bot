#!/usr/bin/env bash
# Runs on the box (library k28): c10 = v9 with aversion 6 (fewer pieces lost in the strong seats, level against v9)
# and the draw-aware repetition term kept for decided games (repetition_draw 0.5 from a value of 0.4 on).  Against
# the old live bot and the policy-network bot next to v9 on the same openings, and against v9 itself.
set -euo pipefail
cd ~/fow/repo
source ~/fow/runs/logs/c24env.sh
LIVE="$LIB python -m sprint.bot.hybrid_bot --checkpoint $HOME/fow/runs/box-v2-128x10/ckpt-best.pt --seed {seed} --variety 6 --book {pair}"
NET="python -m sprint.bot.net_bot --checkpoint $HOME/fow/runs/box-v3-risk-128x10/ckpt-best.pt --temperature 0.3 --seed {seed}"
OPP="--opponent-net $HOME/fow/runs/opp-a/opp.bin"
V9="$V8BF $OPP"
C10="${V9/aversion=3/aversion=6} --option repetition_draw=0.5 --option repetition_draw_from=0.4"
fast c10-live-b 71000 200 "$C10" "$LIVE" &
fast v9-live-b2 71000 200 "$V9" "$LIVE" &
fast c10-net-b 98000 200 "${C10/ --book \{pair\}/}" "$NET" &
fast v9-net-b2 98000 200 "${V9/ --book \{pair\}/}" "$NET" &
fast c10-b 180000 200 "$C10" "$V9" &
wait
