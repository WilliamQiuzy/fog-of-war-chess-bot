#!/usr/bin/env bash
# Runs on the box: how much of the small network's error is the network's?  Two transformers over the 64 squares
# on the same rows (the small networks all end near 1.95 nats on the unseen moves of teams rated 1850+).
cd ~/fow/repo
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 FOW_SEARCH_LIBRARY=$HOME/fow/libs/k21/libfowsearch-popcnt.so
run() { gpu=$1; name=$2; shift 2; CUDA_VISIBLE_DEVICES=$gpu ~/fow/.venv/bin/python -m sprint.train.train_opp --data ~/fow/data/oppdata --out ~/fow/runs/$name "$@" > ~/fow/runs/logs/train-$name.log 2>&1; }
run 0 opp-grid256 --arch grid --width 256 --layers 6 --batch 4096 --epochs 3 --lr 6e-4 &
run 1 opp-grid384 --arch grid --width 384 --layers 8 --batch 4096 --epochs 3 --lr 5e-4 &
wait
echo done > ~/fow/runs/logs/train-opp5.done
