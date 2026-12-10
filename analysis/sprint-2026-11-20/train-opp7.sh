#!/usr/bin/env bash
# Runs on the box after the small teacher: does mirroring the files (rows without castling rights) or weighting the
# strongest movers more help the 384/384 network?  Reference: opp-f 1.0648 same-observation, 1.9506 on the unseen
# moves of teams rated 1850+.
cd ~/fow/repo
while [ ! -f ~/fow/runs/logs/train-opp6.done ]; do sleep 10; done
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 FOW_SEARCH_LIBRARY=$HOME/fow/libs/k21/libfowsearch-popcnt.so CUDA_VISIBLE_DEVICES=1
run() { name=$1; shift; ~/fow/.venv/bin/python -m sprint.train.train_opp --data ~/fow/data/oppdata --out ~/fow/runs/$name "$@" > ~/fow/runs/logs/train-$name.log 2>&1; }
run opp-m --first 384 --second 384 --epochs 12 --mirror 0.5 &
run opp-n --first 384 --second 384 --epochs 12 --strong 1900 75 &
wait
run opp-o --first 384 --second 384 --epochs 16 --mirror 0.5 --strong 1900 75
echo done > ~/fow/runs/logs/train-opp7.done
