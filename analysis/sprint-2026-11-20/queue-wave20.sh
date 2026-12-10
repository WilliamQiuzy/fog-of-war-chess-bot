#!/usr/bin/env bash
# Runs on the box (library k23, wide-vector copy): does letting the network also answer "what does the opponent do
# about a check it cannot see" (reply_net=1) cost anything in play?  In the seats it halves the speculative checks.
# Against the same bot without it, the old live bot and the policy-network bot (which does walk into such checks).
set -euo pipefail
cd ~/fow/repo
source ~/fow/runs/logs/c20env.sh
LIVE="$LIB python -m sprint.bot.hybrid_bot --checkpoint $HOME/fow/runs/box-v2-128x10/ckpt-best.pt --seed {seed} --variety 6 --book {pair}"
NET="python -m sprint.bot.net_bot --checkpoint $HOME/fow/runs/box-v3-risk-128x10/ckpt-best.pt --temperature 0.3 --seed {seed}"
OPP="--opponent-net $HOME/fow/runs/opp-a/opp.bin"
fast v9r-b 140000 200 "$V8BF $OPP --option reply_net=1" "$V8BF $OPP" &
fast v9r-live-b 71000 200 "$V8BF $OPP --option reply_net=1" "$LIVE" &
fast v9r-net-b 98000 200 "${V8BF/ --book \{pair\}/} $OPP --option reply_net=1" "$NET" &
wait
