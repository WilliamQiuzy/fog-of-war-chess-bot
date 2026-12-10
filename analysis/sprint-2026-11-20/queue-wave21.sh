#!/usr/bin/env bash
# Runs on the box (library k24, wide-vector copy): v10 = v9 with the network fitted to the big transformer's
# distribution (opp-q: 1.8925 against 1.945 on the unseen moves of teams rated 1850+, lighter tail) and reply_net=1.
# Against v9 itself, the old live bot, the policy-network bot, and v7 and Misty at 180+2.
set -euo pipefail
cd ~/fow/repo
source ~/fow/runs/logs/c21env.sh
LIVE="$LIB python -m sprint.bot.hybrid_bot --checkpoint $HOME/fow/runs/box-v2-128x10/ckpt-best.pt --seed {seed} --variety 6 --book {pair}"
NET="python -m sprint.bot.net_bot --checkpoint $HOME/fow/runs/box-v3-risk-128x10/ckpt-best.pt --temperature 0.3 --seed {seed}"
MISTY="$HOME/fow/opponents/misty/.venv/bin/python -m sprint.opponents.misty_bot --seed {seed}"
V9="--opponent-net $HOME/fow/runs/opp-a/opp.bin"
V10="--opponent-net $HOME/fow/runs/opp-q/opp.bin --option reply_net=1"
fast v10-b 150000 200 "$V8BF $V10" "$V8BF $V9" &
fast v10-live-b 71000 200 "$V8BF $V10" "$LIVE" &
fast v10-net-b 98000 200 "${V8BF/ --book \{pair\}/} $V10" "$NET" &
WORKERS=16 real v10full-b 111000 100 "$V8B $V10" "$C7B" &
WORKERS=14 real misty-v10-vs-misty16 112000 100 "${V8B/ --book \{pair\}/} $V10" "$MISTY" &
wait
