#!/usr/bin/env bash
# Runs on the box (library k20, wide-vector copy) after the seat test: v9n = v8b with the learned opponent model
# (opp-a, 512/512) in its belief.  Against v8b (which models its opponent with its own evaluation - in a mirror
# that is a model of the very bot it faces, so this match understates v9n), the old live bot, the policy-network
# bot, Misty at 180+2 and v7 at 180+2 (clock use with the network).
set -euo pipefail
cd ~/fow/repo
while [ ! -f ~/fow/runs/logs/seat-net.done ]; do sleep 15; done
source ~/fow/runs/logs/c19env.sh
LIVE="$LIB python -m sprint.bot.hybrid_bot --checkpoint $HOME/fow/runs/box-v2-128x10/ckpt-best.pt --seed {seed} --variety 6 --book {pair}"
NET="python -m sprint.bot.net_bot --checkpoint $HOME/fow/runs/box-v3-risk-128x10/ckpt-best.pt --temperature 0.3 --seed {seed}"
MISTY="$HOME/fow/opponents/misty/.venv/bin/python -m sprint.opponents.misty_bot --seed {seed}"
OPP="--opponent-net $HOME/fow/runs/opp-a/opp.bin"
fast v9n-b 130000 200 "$V8BF $OPP" "$V8BF" &
fast v9n-live-b 71000 200 "$V8BF $OPP" "$LIVE" &
fast v9n-net-b 98000 200 "${V8BF/ --book \{pair\}/} $OPP" "$NET" &
WORKERS=14 real misty-v9n-vs-misty16 112000 100 "${V8B/ --book \{pair\}/} $OPP" "$MISTY" &
WORKERS=16 real v9nfull-b 111000 100 "$V8B $OPP" "$C7B" &
wait
