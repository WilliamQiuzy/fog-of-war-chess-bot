#!/usr/bin/env bash
# Runs on the box: belief quality against ladder teams rated 1850+, 160 archived games per setting.
cd ~/fow/repo
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 FOW_SEARCH_LIBRARY=$HOME/fow/libs/k5/libfowsearch-popcnt.so
run() { label=$1; shift; ~/fow/.venv/bin/python ~/fow/runs/logs/belief-ladder.py 160 1850 "$label" "$@" 2>&1 | grep "n=\|Error\|error" | head -4; }
run "baseline"
run "eval=1" prior_eval_strength=1
run "eval=0.5" prior_eval_strength=0.5
run "capture=9 check=1" prior_capture_weight=9 prior_check_weight=1
run "eval=0.25 capture=9 check=1" prior_eval_strength=0.25 prior_capture_weight=9 prior_check_weight=1
run "eval=0.5 capture=4 check=1" prior_eval_strength=0.5 prior_capture_weight=4 prior_check_weight=1
run "eval=1 capture=3 check=1" prior_eval_strength=1 prior_capture_weight=3 prior_check_weight=1
echo done
