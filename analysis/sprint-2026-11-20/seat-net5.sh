#!/usr/bin/env bash
# Runs on the box (library k25): is knowing the opponent worth anything in play?  The team-aware network in the 360
# strong-team seats, told the true opponent of every game and told nothing (the belief gained 0.37 from being told).
cd ~/fow/repo
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 FOW_SEARCH_LIBRARY=$HOME/fow/libs/k25/libfowsearch-avx2.so
~/fow/.venv/bin/python ~/fow/runs/logs/seat-opponents.py ~/fow/runs/logs/seat-material-1.sample.json ~/fow/runs/logs/seat-opponents.sample.json > ~/fow/runs/logs/seat-net5.txt 2>&1
V8B="aversion=3,tt_megabytes=64,null_reduction=2,late_reduction=1,belief_particles=40000,prior_eval_strength=0.75,prior_floor=0.05,prior_check_weight=0.4,partial_second=1,prior_threads=1,eval=4,unaware=0.3,deepen_fraction=0.15"
export OPPNET=$HOME/fow/runs/opp-team512/opp.bin OPPTEAMS=$HOME/fow/runs/opp-team512/teams.npz WORKERS=24
ORACLE=1 ~/fow/.venv/bin/python ~/fow/runs/logs/seat-detail.py ~/fow/runs/logs/seat-opponents.sample.json 0.45 ~/fow/runs/logs/seat-detail-team-told.json "$V8B" > ~/fow/runs/logs/seat-detail-team-told.log 2>&1 &
ORACLE=0 ~/fow/.venv/bin/python ~/fow/runs/logs/seat-detail.py ~/fow/runs/logs/seat-opponents.sample.json 0.45 ~/fow/runs/logs/seat-detail-team-not-told.json "$V8B" > ~/fow/runs/logs/seat-detail-team-not-told.log 2>&1 &
wait
cd ~/fow
for n in team-told team-not-told; do echo "== $n"; .venv/bin/python runs/logs/seat-balance.py runs/logs/seat-detail-$n.json | head -2; done >> runs/logs/seat-net5.txt 2>&1
echo done > ~/fow/runs/logs/seat-net5.done
