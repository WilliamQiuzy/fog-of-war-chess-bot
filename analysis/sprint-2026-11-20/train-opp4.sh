#!/usr/bin/env bash
# Runs on the box after round three: what knowing the opposing team is worth (the model is told which team moves;
# also scored with the team hidden), and the same shape without it for comparison.
cd ~/fow/repo
while [ ! -f ~/fow/runs/logs/train-opp3.done ]; do sleep 10; done
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 FOW_SEARCH_LIBRARY=$HOME/fow/libs/k20/libfowsearch-popcnt.so
run() { gpu=$1; name=$2; shift 2; CUDA_VISIBLE_DEVICES=$gpu ~/fow/.venv/bin/python -m sprint.train.train_opp --data ~/fow/data/oppdata --out ~/fow/runs/$name "$@" > ~/fow/runs/logs/train-$name.log 2>&1; }
run 0 opp-team512 --first 512 --second 512 --epochs 12 --teams &
run 1 opp-team384 --first 384 --second 384 --epochs 12 --teams &
wait
echo done > ~/fow/runs/logs/train-opp4.done
