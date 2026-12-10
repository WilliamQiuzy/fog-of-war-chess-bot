#!/usr/bin/env bash
# Runs on the box: the belief-quality score for a grid of belief settings (120 games each).
cd ~/fow/repo
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 FOW_SEARCH_LIBRARY=$HOME/fow/libs/k4/libfowsearch-popcnt.so
run() { label=$1; shift; ~/fow/.venv/bin/python ~/fow/runs/logs/belief-score.py 60 "$label" "$@" -- cand-c4-vs-live-v2-fast misty-c4-vs-misty16 2>&1 | grep "n="; }
run "weight_strength=0" guide.weight_strength=0
run "weight_strength=0.6" guide.weight_strength=0.6
run "weight_strength=1" guide.weight_strength=1
run "thin_strength=0" guide.thin_strength=0
run "thin_strength=1" guide.thin_strength=1
run "capture_weight=3" prior_capture_weight=3
run "capture_weight=8" prior_capture_weight=8
run "check_weight=1" prior_check_weight=1
run "check_weight=8" prior_check_weight=8
run "floor=0.1" prior_floor=0.1
echo done
