#!/usr/bin/env bash
# Runs on the box (library k29): the root term `blind` -- what the opponent's replies that I would not see
# threaten (a quiet reply to a square outside my view that newly attacks a piece of mine: value if I answer
# less value if I pass), by the learned model's probabilities, taken off the best few root moves.  Why: on
# the ladder a hidden winning attack by a bishop, rook or queen is open to 1900+ teams in 8.4% of their
# level positions against us and to us in 2.3% against them, and we move the piece away 30% of the time.
# c12 = v9 + blind 1, c13 = v9 + blind 2.5; same openings as waves 26/27 (v9-live-b2, v9-net-b2 the references).
set -euo pipefail
cd ~/fow/repo
source ~/fow/runs/logs/c25env.sh
LIVE="$LIB python -m sprint.bot.hybrid_bot --checkpoint $HOME/fow/runs/box-v2-128x10/ckpt-best.pt --seed {seed} --variety 6 --book {pair}"
NET="python -m sprint.bot.net_bot --checkpoint $HOME/fow/runs/box-v3-risk-128x10/ckpt-best.pt --temperature 0.3 --seed {seed}"
OPP="--opponent-net $HOME/fow/runs/opp-a/opp.bin"
V9="$V8BF $OPP"
C12="$V9 --option blind=1"
C13="$V9 --option blind=2.5"
fast c12-b 180000 200 "$C12" "$V9" &
fast c13-b 180000 200 "$C13" "$V9" &
fast c12-live-b 71000 200 "$C12" "$LIVE" &
( wait_for c11-net-b; fast c12-net-b 98000 200 "${C12/ --book \{pair\}/}" "$NET" ) &
wait
