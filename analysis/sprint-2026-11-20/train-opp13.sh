#!/usr/bin/env bash
# Runs on the box: teams change their bots (Greek Gift is on its 30th version) - does weighting recent games more
# predict the newest games better?  Rows with the game's date are in ~/fow/data/oppdata2; "last 10 days" in the
# report is the target.  All 384/384 with mirrored rows.
cd ~/fow/repo
while [ ! -f ~/fow/runs/logs/train-opp11.done ]; do sleep 10; done
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 FOW_SEARCH_LIBRARY=$HOME/fow/libs/k22/libfowsearch-popcnt.so CUDA_VISIBLE_DEVICES=1
run() { name=$1; shift; ~/fow/.venv/bin/python -m sprint.train.train_opp --data ~/fow/data/oppdata2 --out ~/fow/runs/$name --first 384 --second 384 --epochs 12 --mirror 0.5 "$@" > ~/fow/runs/logs/train-$name.log 2>&1; }
run opp-t0 &
run opp-t21 --halflife 21 &
wait
run opp-t10 --halflife 10 &
run opp-t40 --halflife 40 &
wait
echo done > ~/fow/runs/logs/train-opp13.done
