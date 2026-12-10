#!/usr/bin/env bash
# Runs on the box: the same small networks told, piece by piece, whether it is attacked and whether it is guarded
# (rows in ~/fow/data/oppdata-rel).  Reference without: 384/384 1.0648 same-observation, 1.9506 unseen 1850+;
# the small transformer 1.0265 and 1.8863.  Then the plain 512/512 fitted to that transformer's distribution.
cd ~/fow/repo
while [ ! -f ~/fow/runs/logs/train-opp7.done ]; do sleep 10; done
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 FOW_SEARCH_LIBRARY=$HOME/fow/libs/k22/libfowsearch-popcnt.so CUDA_VISIBLE_DEVICES=1
run() { name=$1; data=$2; shift 2; ~/fow/.venv/bin/python -m sprint.train.train_opp --data ~/fow/data/$data --out ~/fow/runs/$name "$@" > ~/fow/runs/logs/train-$name.log 2>&1; }
run opp-rel384 oppdata-rel --first 384 --second 384 --epochs 12 &
run opp-rel512 oppdata-rel --first 512 --second 512 --epochs 12 &
wait
echo done > ~/fow/runs/logs/train-opp10a.done
run opp-p oppdata --first 512 --second 512 --epochs 8 --teacher ~/fow/runs/opp-grid192/opp.pt
echo done > ~/fow/runs/logs/train-opp10.done
