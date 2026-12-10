#!/usr/bin/env bash
# Runs on the box (replaces queue-wave2).  Against the candidate, book openings, library k5 on both sides:
#  now:  op1-b (opponent model: prior_eval_strength 1), av4-b (risk aversion 4);
#  then: av1-b after prune-b; time-b (a time plan that spends about twice as much, at 180+2) after av2-b.
set -euo pipefail
cd ~/fow/repo
source ~/fow/runs/logs/c6env.sh
fast op1-b 68000 200 "$C4 --option prior_eval_strength=1" "$C4"
fast av4-b 64000 200 "$C4 --option aversion=4" "$C4"
(wait_for prune-b; fast av1-b 65000 200 "$C4 --option aversion=1" "$C4") &
(wait_for av2-b; real time-b 67000 100 "$C4 --option time_share=0.06 --option time_base=1.2 --option time_cap=14" "$C4") &
wait
