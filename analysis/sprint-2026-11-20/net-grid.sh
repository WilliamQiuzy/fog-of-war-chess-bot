#!/usr/bin/env bash
# Runs on the box: does a larger network make the belief better?  Same data, three sizes (v2 training run).
cd ~/fow/repo
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 FOW_SEARCH_LIBRARY=$HOME/fow/libs/k5/libfowsearch-popcnt.so
for net in box-v2-128x10 box-v2-192x12 box-v2-256x15; do
  WHO=Preface NET=$net ~/fow/.venv/bin/python ~/fow/runs/logs/belief-score.py 100 "own: $net" max_particles=60000 -- ladder-preface 2>&1 | grep "n=\|rror" | head -2
  NET=$net ~/fow/.venv/bin/python ~/fow/runs/logs/belief-ladder.py 160 1850 "1850+: $net" max_particles=60000 2>&1 | grep "n=\|rror" | head -2
done
echo done
