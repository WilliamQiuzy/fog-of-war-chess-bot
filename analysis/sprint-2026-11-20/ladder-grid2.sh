#!/usr/bin/env bash
# Runs on the box: belief quality (a) in our own 76 ladder games and (b) against ladder teams rated 1850+.
cd ~/fow/repo
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 FOW_SEARCH_LIBRARY=$HOME/fow/libs/k5/libfowsearch-popcnt.so
own() { label=$1; shift; WHO=Preface ~/fow/.venv/bin/python ~/fow/runs/logs/belief-score.py 100 "own: $label" "$@" -- ladder-preface 2>&1 | grep "n=\|Error\|error" | head -2; }
top() { label=$1; shift; ~/fow/.venv/bin/python ~/fow/runs/logs/belief-ladder.py 160 1850 "1850+: $label" "$@" 2>&1 | grep "n=\|Error\|error" | head -2; }
both() { own "$@"; top "$@"; }
own "baseline"
both "capture=4 check=1" prior_capture_weight=4 prior_check_weight=1
own "capture=9 check=1" prior_capture_weight=9 prior_check_weight=1
both "capture=20 check=1" prior_capture_weight=20 prior_check_weight=1
both "capture=9 check=3" prior_capture_weight=9 prior_check_weight=3
both "capture=9 check=0.5" prior_capture_weight=9 prior_check_weight=0.5
both "capture=9 check=1 floor=0.05" prior_capture_weight=9 prior_check_weight=1 prior_floor=0.05
both "capture=9 check=1 weight_strength=0.15" prior_capture_weight=9 prior_check_weight=1 guide.weight_strength=0.15
both "capture=9 check=1 weight_strength=0.5" prior_capture_weight=9 prior_check_weight=1 guide.weight_strength=0.5
both "capture=9 check=1 thin=0.6" prior_capture_weight=9 prior_check_weight=1 guide.thin_strength=0.6
own "eval=1" prior_eval_strength=1
echo done
