#!/usr/bin/env bash
# Runs on the box: the belief-quality score with the evaluation-based opponent model (library k5).
cd ~/fow/repo
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 FOW_SEARCH_LIBRARY=$HOME/fow/libs/k5/libfowsearch-popcnt.so
run() { label=$1; shift; ~/fow/.venv/bin/python ~/fow/runs/logs/belief-score.py 60 "$label" "$@" -- cand-c4-vs-live-v2-fast misty-c4-vs-misty16 2>&1 | grep "n=\|Error\|error" | head -5; }
run "baseline (k5)"
run "eval_strength=0.5" prior_eval_strength=0.5
run "eval_strength=1" prior_eval_strength=1
run "eval_strength=2" prior_eval_strength=2
run "eval_strength=4" prior_eval_strength=4
echo done
