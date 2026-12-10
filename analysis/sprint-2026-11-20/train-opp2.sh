#!/usr/bin/env bash
# Runs on the box: second round of fits (first round: 256/256 1.974, 512/512 1.945, 1024/1024 1.953 nats on the unseen
# moves of teams rated 1850+, hand-written 2.524, uniform 2.721; history input no help).  Which objective, how long.
cd ~/fow/repo
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
run() { gpu=$1; name=$2; shift 2; CUDA_VISIBLE_DEVICES=$gpu ~/fow/.venv/bin/python -m sprint.train.train_opp --data ~/fow/data/oppdata --out ~/fow/runs/$name "$@" > ~/fow/runs/logs/train-$name.log 2>&1; }
run 0 opp-e --first 256 --second 256 --epochs 12 &
run 0 opp-f --first 384 --second 384 --epochs 12 &
run 1 opp-g --first 256 --second 256 --epochs 12 --objective same &
run 1 opp-h --first 256 --second 256 --epochs 12 --objective full &
wait
echo done > ~/fow/runs/logs/train-opp2.done
