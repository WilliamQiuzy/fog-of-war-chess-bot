#!/usr/bin/env bash
# Runs on the box (library k28): c11 = v9 with only the draw-aware repetition term kept for decided games
# (repetition_draw 0.5 from a value of 0.4 on); the aversion stays at 3.  c10 (the same with aversion 6) scored
# 52.8% of 246 against v9 but 2-3 points under v9 against the old live bot and the policy-network bot; this
# separates the two changes.  Same openings as wave 26, so v9-live-b2 and v9-net-b2 are the reference arms.
set -euo pipefail
cd ~/fow/repo
source ~/fow/runs/logs/c24env.sh
LIVE="$LIB python -m sprint.bot.hybrid_bot --checkpoint $HOME/fow/runs/box-v2-128x10/ckpt-best.pt --seed {seed} --variety 6 --book {pair}"
NET="python -m sprint.bot.net_bot --checkpoint $HOME/fow/runs/box-v3-risk-128x10/ckpt-best.pt --temperature 0.3 --seed {seed}"
OPP="--opponent-net $HOME/fow/runs/opp-a/opp.bin"
V9="$V8BF $OPP"
C11="$V9 --option repetition_draw=0.5 --option repetition_draw_from=0.4"
fast c11-live-b 71000 200 "$C11" "$LIVE" &
fast c11-net-b 98000 200 "${C11/ --book \{pair\}/}" "$NET" &
fast c11-b 180000 200 "$C11" "$V9" &
wait
