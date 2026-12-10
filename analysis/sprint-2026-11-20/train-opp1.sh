#!/usr/bin/env bash
# Runs on the box: first fits of the learned opponent model (15.2M rows of teams rated 1500+).
#  a 512/512;  b the same with the two previous moves as input (what history is worth);  c 256/256;  d 1024/1024.
cd ~/fow/repo
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
run() { gpu=$1; name=$2; shift 2; CUDA_VISIBLE_DEVICES=$gpu ~/fow/.venv/bin/python -m sprint.train.train_opp --data ~/fow/data/oppdata --out ~/fow/runs/$name "$@" > ~/fow/runs/logs/train-$name.log 2>&1; }
run 0 opp-a --first 512 --second 512 &
run 0 opp-b --first 512 --second 512 --history &
run 1 opp-c --first 256 --second 256 &
run 1 opp-d --first 1024 --second 1024 &
wait
echo done > ~/fow/runs/logs/train-opp1.done
