#!/usr/bin/env bash
# Runs on the box (library k19): the learned opponent model in the belief, on the balanced sample of ladder games
# (40 per team rated 1850+).  Hand-written model on the same sample: -5.29 log truth weight, truth gone 5.2%.
cd ~/fow/repo
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 FOW_SEARCH_LIBRARY=$HOME/fow/libs/k19/libfowsearch-popcnt.so EVAL=4 WORKERS=22
BASE="max_particles=40000 prior_threads=1 prior_eval_strength=0.75 prior_check_weight=0.4 prior_castle_weight=12"
run() { label=$1; net=$2; shift 2; OPPNET=$HOME/fow/runs/$net/opp.bin ~/fow/.venv/bin/python ~/fow/runs/logs/belief-teams.py 40 1850 "$label" $BASE "$@" > ~/fow/runs/logs/belief-grid8-$label.log 2>&1; }
run net-g opp-g prior_floor=0.05 &
run net-g-floor02 opp-g prior_floor=0.02 &
run net-g-sharp08 opp-g prior_floor=0.05 prior_net=0.8 &
run net-f opp-f prior_floor=0.05 &
wait
echo done > ~/fow/runs/logs/belief-grid8.done
