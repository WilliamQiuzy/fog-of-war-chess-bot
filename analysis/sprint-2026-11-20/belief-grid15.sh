#!/usr/bin/env bash
# Runs on the box (library k25): the opponent guessed from the belief's own evidence (how likely each known team made
# what was observed), on the ladder sample.  References with the team-aware network: told the true team -3.781,
# told nothing -4.153.
cd ~/fow/repo
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 FOW_SEARCH_LIBRARY=$HOME/fow/libs/k25/libfowsearch-avx2.so EVAL=4 WORKERS=${WORKERS:-22}
export OPPNET=$HOME/fow/runs/opp-team512/opp.bin OPPTEAMS=$HOME/fow/runs/opp-team512/teams.npz
BASE="max_particles=40000 prior_threads=1 prior_floor=0.05"
run() { label=$1; shift; env "$@" nice -n 3 ~/fow/.venv/bin/python ~/fow/runs/logs/belief-identify.py 40 1850 "$label" $BASE > ~/fow/runs/logs/belief-grid15-$label.log 2>&1; }
run evidence-mix MODE=mix &
run evidence-sure MODE=sure SURE=0.8 &
run evidence-mix-temper05 MODE=mix TEMPER=0.5 &
wait
echo done > ~/fow/runs/logs/belief-grid15.done
