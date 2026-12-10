#!/usr/bin/env bash
# Runs on the box; each match takes the slot of one that ends.  All against the candidate with book openings:
#  - av4-b / av1-b: risk aversion at 4 and at 1 (90+1);
#  - md6-b: depth capped at 6 (90+1);
#  - time-b: a time plan that spends about twice as much per move, at the real 180+2.
set -euo pipefail
cd ~/fow/repo
source ~/fow/runs/logs/c5env.sh
(wait_for tt64-b; fast av4-b 64000 200 "$C4 --option aversion=4" "$C4") &
(wait_for prune-b; fast av1-b 65000 200 "$C4 --option aversion=1" "$C4") &
(wait_for md4-b; fast md6-b 66000 200 "$C4 --option max_depth=6" "$C4") &
(wait_for av2-b; real time-b 67000 100 "$C4 --option time_share=0.06 --option time_base=1.2 --option time_cap=14" "$C4") &
wait
