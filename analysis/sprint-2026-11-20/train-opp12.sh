#!/usr/bin/env bash
# Runs on the box once the larger transformer (opp-grid256) is fitted: small networks fitted to its distribution,
# with the mirrored rows (which helped on their own: 384/384 1.9506 -> 1.9354 on the unseen moves of teams 1850+).
cd ~/fow/repo
while [ ! -f ~/fow/runs/logs/train-opp5.done ]; do sleep 10; done
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 FOW_SEARCH_LIBRARY=$HOME/fow/libs/k22/libfowsearch-popcnt.so
run() { gpu=$1; name=$2; shift 2; CUDA_VISIBLE_DEVICES=$gpu ~/fow/.venv/bin/python -m sprint.train.train_opp --data ~/fow/data/oppdata --out ~/fow/runs/$name "$@" > ~/fow/runs/logs/train-$name.log 2>&1; }
tail -1 ~/fow/runs/logs/train-opp-grid256.log > ~/fow/runs/logs/train-opp12.log
run 0 opp-q --first 512 --second 512 --epochs 10 --mirror 0.5 --teacher ~/fow/runs/opp-grid256/opp.pt &
run 0 opp-r --first 384 --second 384 --epochs 10 --mirror 0.5 --teacher ~/fow/runs/opp-grid256/opp.pt &
wait
echo done > ~/fow/runs/logs/train-opp12.done
