#!/usr/bin/env bash
# Runs on the box (library k19): which size of the learned opponent model, on the same ladder sample.
# So far: hand-written -5.287 / 5.2% gone; 256 fitted to the same-observation set only -4.419 / 1.9%; 384 (both objectives) -4.163 / 1.8%.
cd ~/fow/repo
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 FOW_SEARCH_LIBRARY=$HOME/fow/libs/k19/libfowsearch-popcnt.so EVAL=4 WORKERS=22
BASE="max_particles=40000 prior_threads=1 prior_eval_strength=0.75 prior_check_weight=0.4 prior_castle_weight=12 prior_floor=0.05"
run() { label=$1; net=$2; shift 2; OPPNET=$HOME/fow/runs/$net/opp.bin ~/fow/.venv/bin/python ~/fow/runs/logs/belief-teams.py 40 1850 "$label" $BASE "$@" > ~/fow/runs/logs/belief-grid9-$label.log 2>&1; }
run net-e opp-e &
run net-a opp-a &
run net-h opp-h &
run net-f-sharp12 opp-f prior_net=1.2 &
wait
echo done > ~/fow/runs/logs/belief-grid9.done
