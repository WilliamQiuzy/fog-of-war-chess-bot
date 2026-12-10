#!/usr/bin/env bash
# Runs on the box (library k30): `blind` with the surprise discount (a threat counts by (1 - q)^2, q the reply's
# share among their quiet replies outside my view -- a reply everyone expects is one my belief will hold).
# c14 = v9 + blind 1, c15 = v9 + blind 3.  In our ladder games against 1900+ teams the choice then changes in
# 5.0% / 9.5% of moves.  Same openings as waves 26-28.
set -euo pipefail
cd ~/fow/repo
source ~/fow/runs/logs/c26env.sh
LIVE="$LIB python -m sprint.bot.hybrid_bot --checkpoint $HOME/fow/runs/box-v2-128x10/ckpt-best.pt --seed {seed} --variety 6 --book {pair}"
OPP="--opponent-net $HOME/fow/runs/opp-a/opp.bin"
V9="$V8BF $OPP"
C14="$V9 --option blind=1"
C15="$V9 --option blind=3"
fast c14-b 180000 200 "$C14" "$V9" &
fast c15-b 180000 200 "$C15" "$V9" &
fast c15-live-b 71000 200 "$C15" "$LIVE" &
wait
