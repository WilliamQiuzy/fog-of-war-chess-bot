#!/usr/bin/env bash
# Runs on the box (library k24): what knowing the opponent is worth to the belief - the team-aware network told the
# true team of every game of the ladder sample (an oracle), and not told.  Plain 512/512: -4.117, gone 1.6%.
cd ~/fow/repo
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 FOW_SEARCH_LIBRARY=$HOME/fow/libs/k24/libfowsearch-avx2.so EVAL=4 WORKERS=26
export OPPNET=$HOME/fow/runs/opp-team512/opp.bin OPPTEAMS=$HOME/fow/runs/opp-team512/teams.npz
BASE="max_particles=40000 prior_threads=1 prior_floor=0.05"
ORACLE=1 ~/fow/.venv/bin/python ~/fow/runs/logs/belief-teams.py 40 1850 team-told $BASE > ~/fow/runs/logs/belief-grid12-told.log 2>&1 &
ORACLE=0 ~/fow/.venv/bin/python ~/fow/runs/logs/belief-teams.py 40 1850 team-not-told $BASE > ~/fow/runs/logs/belief-grid12-not-told.log 2>&1 &
wait
echo done > ~/fow/runs/logs/belief-grid12.done
