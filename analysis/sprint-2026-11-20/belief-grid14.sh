#!/usr/bin/env bash
# Runs on the box (library k24), at low priority beside the v10 matches: the belief metric did not follow the per-move
# error (plain 512 at 6 epochs -4.117; distilled, better per move, -4.13 and -4.16).  Is a smoother model what it
# wants?  The plain network tempered (0.85 is its per-move optimum), a shorter fit, and the distilled one tempered.
cd ~/fow/repo
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 FOW_SEARCH_LIBRARY=$HOME/fow/libs/k24/libfowsearch-avx2.so
CUDA_VISIBLE_DEVICES=1 ~/fow/.venv/bin/python -m sprint.train.train_opp --data ~/fow/data/oppdata --out ~/fow/runs/opp-u --first 512 --second 512 --epochs 3 --mirror 0.5 > ~/fow/runs/logs/train-opp-u.log 2>&1
export EVAL=4 WORKERS=18
BASE="max_particles=40000 prior_threads=1 prior_floor=0.05"
bel() { label=$1; net=$2; shift 2; OPPNET=$HOME/fow/runs/$net/opp.bin nice -n 5 ~/fow/.venv/bin/python ~/fow/runs/logs/belief-teams.py 40 1850 "$label" $BASE "$@" > ~/fow/runs/logs/belief-grid14-$label.log 2>&1; }
bel net-a-sharp085 opp-a prior_net=0.85 &
bel net-u-3epochs opp-u &
bel net-q-sharp085 opp-q prior_net=0.85 &
wait
echo done > ~/fow/runs/logs/belief-grid14.done
