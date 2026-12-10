#!/usr/bin/env bash
# Runs on the box (library k27): v9 with aversion 6 in the strong seats (v9: 10.9 avoidable piece losses per 1000
# level-material moves, 22.4 pieces won).
cd ~/fow/repo
V9="aversion=6,tt_megabytes=64,null_reduction=2,late_reduction=1,belief_particles=40000,prior_eval_strength=0.75,prior_floor=0.05,prior_check_weight=0.4,partial_second=1,prior_threads=1,eval=4,unaware=0.3,deepen_fraction=0.15"
OPPNET=$HOME/fow/runs/opp-a/opp.bin PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 FOW_SEARCH_LIBRARY=$HOME/fow/libs/k27/libfowsearch-avx2.so WORKERS=20 ~/fow/.venv/bin/python ~/fow/runs/logs/seat-detail.py \
  ~/fow/runs/logs/seat-material-1.sample.json 0.45 ~/fow/runs/logs/seat-detail-av6.json "$V9" > ~/fow/runs/logs/seat-detail-av6.log 2>&1
cd ~/fow
{ .venv/bin/python runs/logs/seat-balance.py runs/logs/seat-detail-av6.json | head -2; .venv/bin/python runs/logs/seat-offense.py runs/logs/seat-detail-av6.json | head -3; } > runs/logs/seat-net7.txt 2>&1
echo done > ~/fow/runs/logs/seat-net7.done
