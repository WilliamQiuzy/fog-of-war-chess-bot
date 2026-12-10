#!/usr/bin/env bash
# Runs on the box (library k16 = k15 + prior_fade + prior_castle_weight), both bots v8b:
#  fade: the prior bonus scaled by 1 - standing^2 (no longer worth a rook when the game is decided);
#  rd05: a repeated placement counts as half a draw (stop repeating when ahead, seek it when behind).
set -euo pipefail
cd ~/fow/repo
source ~/fow/runs/logs/c17env.sh
fast v8c-fade 122000 200 "$V8BF --option prior_fade=1" "$V8BF" &
fast v8c-rd05 123000 200 "$V8BF --option repetition_draw=0.5" "$V8BF" &
wait
