#!/usr/bin/env bash
# Runs on the box: third round, shapes for the final model (belief metric so far: 256 -4.30, 384 -4.16, 512 at 6 epochs -4.12).
cd ~/fow/repo
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 FOW_SEARCH_LIBRARY=$HOME/fow/libs/k20/libfowsearch-popcnt.so
run() { gpu=$1; name=$2; shift 2; CUDA_VISIBLE_DEVICES=$gpu ~/fow/.venv/bin/python -m sprint.train.train_opp --data ~/fow/data/oppdata --out ~/fow/runs/$name "$@" > ~/fow/runs/logs/train-$name.log 2>&1; }
run 0 opp-i --first 512 --second 512 --epochs 12 &
run 0 opp-j --first 1024 --second 256 --epochs 12 &
run 1 opp-k --first 768 --second 384 --epochs 12 &
run 1 opp-l --first 512 --second 512 --epochs 20 &
wait
echo done > ~/fow/runs/logs/train-opp3.done
