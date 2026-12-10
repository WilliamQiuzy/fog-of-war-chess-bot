#!/usr/bin/env bash
# Runs on the box (replaces queue-wave3).  c6 = the candidate + risk aversion 2 + table and pruning + a belief of 60000.
#  after prune-b: c6 against the live bot (v2 network, hand-written evaluation), 90+1 — c4 scored 70% there;
#  after av2-b:   c6 with a time plan that spends about twice as much against c6, at the real 180+2;
#  after av4-b:   c6 against Misty at 180+2 — c4 scored 72% there, the live bot 59%.
set -euo pipefail
cd ~/fow/repo
source ~/fow/runs/logs/c6env.sh
C6="$C4 --option belief_particles=60000 --option aversion=2 --option tt_megabytes=64 --option null_reduction=2 --option late_reduction=1"
LIVE="$LIB python -m sprint.bot.hybrid_bot --checkpoint $HOME/fow/runs/box-v2-128x10/ckpt-best.pt --seed {seed} --variety 6 --book {pair}"
MISTY="$HOME/fow/opponents/misty/.venv/bin/python -m sprint.opponents.misty_bot --seed {seed}"
(wait_for prune-b; fast c6-live-b 71000 200 "$C6" "$LIVE") &
(wait_for av2-b; real c6time-b 72000 100 "$C6 --option time_share=0.06 --option time_base=1.2 --option time_cap=14" "$C6") &
(wait_for av4-b; WORKERS=14 real misty-c6-vs-misty16 73000 100 "${C6/ --book \{pair\}/}" "$MISTY") &
wait
