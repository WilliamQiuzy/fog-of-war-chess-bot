#!/usr/bin/env bash
# Runs on the box; each match takes the slot of one that ends.  All against the candidate, 90+1:
#  - av4 / av1: risk aversion over particles at 4 and at 1 (av2 is already running), library k4;
#  - md3: depth capped at 3 (md4 is running).
set -euo pipefail
cd ~/fow/repo
source ~/fow/runs/logs/c4env.sh
K4="env FOW_SEARCH_LIBRARY=$HOME/fow/libs/k4/libfowsearch-popcnt.so"
(wait_for half-vs-c4; fast av4-vs-c4-fast 56000 200 "$K4 $BOT $EVAL $OPTS --option aversion=4" "$C4") &
(wait_for tt64-vs-c4-fast; fast av1-vs-c4-fast 57000 200 "$K4 $BOT $EVAL $OPTS --option aversion=1" "$C4") &
(wait_for md4-vs-c4-fast; fast md3-vs-c4-fast 51000 200 "$C4 --option max_depth=3" "$C4") &
wait
