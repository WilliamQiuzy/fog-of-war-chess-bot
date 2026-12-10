#!/usr/bin/env bash
# Runs on the box (library k24): v8b (hand-written opponent model, as uploaded: no castling factor) in the 360 seats
# under the stricter judge, to set beside v9's 10.9 avoidable piece losses per 1000 moves at level material.
cd ~/fow/repo
V8B="aversion=3,tt_megabytes=64,null_reduction=2,late_reduction=1,belief_particles=40000,prior_eval_strength=0.75,prior_floor=0.05,prior_check_weight=0.4,partial_second=1,prior_threads=1,eval=4,unaware=0.3,deepen_fraction=0.15"
PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 FOW_SEARCH_LIBRARY=$HOME/fow/libs/k24/libfowsearch-avx2.so WORKERS=40 ~/fow/.venv/bin/python ~/fow/runs/logs/seat-detail.py \
  ~/fow/runs/logs/seat-material-1.sample.json 0.45 ~/fow/runs/logs/seat-detail-v8b-sound.json "$V8B" > ~/fow/runs/logs/seat-detail-v8b-sound.log 2>&1
cd ~/fow
{ .venv/bin/python runs/logs/seat-balance.py runs/logs/seat-detail-v8b-sound.json | head -3; .venv/bin/python runs/logs/seat-balance.py runs/logs/seat-detail-neta.json | head -3; } > runs/logs/seat-net4.txt 2>&1
echo done > ~/fow/runs/logs/seat-net4.done
