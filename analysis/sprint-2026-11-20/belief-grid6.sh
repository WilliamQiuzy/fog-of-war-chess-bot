#!/usr/bin/env bash
# Runs on the box (library k16): how large the castling factor of the opponent model should be (20 gave
# -5.494 -> -5.300 and truth gone 6.6% -> 5.3% on the same sample; strength and check factor added nothing).
cd ~/fow/repo
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 FOW_SEARCH_LIBRARY=$HOME/fow/libs/k16/libfowsearch-popcnt.so EVAL=4 WORKERS=20
BASE="max_particles=40000 prior_floor=0.05 prior_threads=1 prior_eval_strength=0.75 prior_check_weight=0.4"
run() { label=$1; shift; ~/fow/.venv/bin/python ~/fow/runs/logs/belief-teams.py 40 1850 "$label" $BASE "$@" > ~/fow/runs/logs/belief-grid6-$label.log 2>&1; }
run castle6 prior_castle_weight=6 &
run castle12 prior_castle_weight=12 &
run castle40 prior_castle_weight=40 &
wait
echo done > ~/fow/runs/logs/belief-grid6.done
