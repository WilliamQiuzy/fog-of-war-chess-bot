#!/usr/bin/env bash
# Runs on the box (library k27): v9 with the draw-aware repetition term (a repeated placement moves half of the
# value of the move to 0: stops repeating when ahead, takes the draw when behind) and with a stronger aversion
# (6: it answered a few more of the unseen threats of ladder teams), each and together against v9 as it is.
set -euo pipefail
cd ~/fow/repo
source ~/fow/runs/logs/c23env.sh
OPP="--opponent-net $HOME/fow/runs/opp-a/opp.bin"
V9="$V8BF $OPP"
fast rd05-b 177000 200 "$V9 --option repetition_draw=0.5" "$V9" &
fast av6-b 178000 200 "${V9/aversion=3/aversion=6}" "$V9" &
fast rd05av6-b 179000 200 "${V9/aversion=3/aversion=6} --option repetition_draw=0.5" "$V9" &
wait
