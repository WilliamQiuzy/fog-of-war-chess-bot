#!/usr/bin/env bash
# Runs on the box after ladder-grid2: a larger belief, in our own ladder games and against 1850+ teams.
cd ~/fow/repo
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 FOW_SEARCH_LIBRARY=$HOME/fow/libs/k5/libfowsearch-popcnt.so
while ! grep -q "^done" ~/fow/runs/logs/ladder-grid2.log; do sleep 5; done
own() { label=$1; shift; WHO=Preface ~/fow/.venv/bin/python ~/fow/runs/logs/belief-score.py 100 "own: $label" "$@" -- ladder-preface 2>&1 | grep "n=\|Error\|error" | head -2; }
top() { label=$1; shift; ~/fow/.venv/bin/python ~/fow/runs/logs/belief-ladder.py 160 1850 "1850+: $label" "$@" 2>&1 | grep "n=\|Error\|error" | head -2; }
both() { own "$@"; top "$@"; }
both "particles=60000" max_particles=60000
both "capture=9 check=1 particles=60000" prior_capture_weight=9 prior_check_weight=1 max_particles=60000
both "capture=9 check=1 particles=150000" prior_capture_weight=9 prior_check_weight=1 max_particles=150000
echo done
