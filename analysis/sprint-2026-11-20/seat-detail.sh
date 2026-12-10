#!/usr/bin/env bash
# Runs on the box: v8b in the 360 strong-team seats, every position kept for a breakdown of the pieces lost.
cd ~/fow/repo
V8B="aversion=3,tt_megabytes=64,null_reduction=2,late_reduction=1,belief_particles=40000,prior_eval_strength=0.75,prior_floor=0.05,prior_check_weight=0.4,partial_second=1,prior_threads=1,eval=4,unaware=0.3,deepen_fraction=0.15"
PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 FOW_SEARCH_LIBRARY=$HOME/fow/libs/k15/libfowsearch-popcnt.so WORKERS=${WORKERS:-60} ~/fow/.venv/bin/python ~/fow/runs/logs/seat-detail.py \
  ~/fow/runs/logs/seat-material-1.sample.json 0.45 ~/fow/runs/logs/seat-detail-1.json "$V8B" > ~/fow/runs/logs/seat-detail-1.log 2>&1
echo done >> ~/fow/runs/logs/seat-detail-1.log
