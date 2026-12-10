#!/usr/bin/env bash
# Runs on the box (library k16): the opponent model refitted to strong teams' unseen moves (castling factor,
# a higher strength, a lower check factor), scored on the balanced sample of ladder games (40 per team rated 1850+).
cd ~/fow/repo
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 FOW_SEARCH_LIBRARY=$HOME/fow/libs/k16/libfowsearch-popcnt.so EVAL=4 WORKERS=13
BASE="max_particles=40000 prior_floor=0.05 prior_threads=1"
run() { label=$1; shift; ~/fow/.venv/bin/python ~/fow/runs/logs/belief-teams.py 40 1850 "$label" $BASE "$@" > ~/fow/runs/logs/belief-grid5-$label.log 2>&1; }
run now prior_eval_strength=0.75 prior_check_weight=0.4 &
run castle20 prior_eval_strength=0.75 prior_check_weight=0.4 prior_castle_weight=20 &
run s10-c02-castle20 prior_eval_strength=1.0 prior_check_weight=0.2 prior_castle_weight=20 &
run s12-c01-castle20 prior_eval_strength=1.2 prior_check_weight=0.1 prior_castle_weight=20 &
run s12-c04-castle20 prior_eval_strength=1.2 prior_check_weight=0.4 prior_castle_weight=20 &
wait
echo done > ~/fow/runs/logs/belief-grid5.done
