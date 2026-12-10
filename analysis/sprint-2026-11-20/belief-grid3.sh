#!/usr/bin/env bash
# Runs on the box: the opponent model's strength with the other belief settings around it.
cd ~/fow/repo
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 FOW_SEARCH_LIBRARY=$HOME/fow/libs/k5/libfowsearch-popcnt.so
run() { label=$1; shift; ~/fow/.venv/bin/python ~/fow/runs/logs/belief-score.py 60 "$label" "$@" -- cand-c4-vs-live-v2-fast misty-c4-vs-misty16 2>&1 | grep "n=\|Error\|error" | head -5; }
run "eval=0.75" prior_eval_strength=0.75
run "eval=1.5" prior_eval_strength=1.5
run "eval=1 check=1" prior_eval_strength=1 prior_check_weight=1
run "eval=1 capture=2" prior_eval_strength=1 prior_capture_weight=2
run "eval=1 weight_strength=0.15" prior_eval_strength=1 guide.weight_strength=0.15
run "eval=1 weight_strength=0.5" prior_eval_strength=1 guide.weight_strength=0.5
run "eval=1 thin=0.6" prior_eval_strength=1 guide.thin_strength=0.6
run "eval=1 floor=0.03" prior_eval_strength=1 prior_floor=0.03
echo done
