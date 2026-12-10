#!/usr/bin/env bash
# Runs on the box: small transformers over the pieces (the big one over the squares reaches 1.7865 on the unseen moves
# of teams rated 1850+ where every plain network stops at 1.95) - how small can it be and keep that?  A model
# of this kind could run on the particles that carry most of a belief's weight.
cd ~/fow/repo
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 FOW_SEARCH_LIBRARY=$HOME/fow/libs/k22/libfowsearch-popcnt.so CUDA_VISIBLE_DEVICES=1
run() { name=$1; shift; ~/fow/.venv/bin/python -m sprint.train.train_opp --data ~/fow/data/oppdata2 --out ~/fow/runs/$name --arch pieces --batch 4096 --mirror 0.5 "$@" > ~/fow/runs/logs/train-$name.log 2>&1; }
run opp-pc128x3 --width 128 --layers 3 --epochs 3 --lr 1e-3
run opp-pc192x4 --width 192 --layers 4 --epochs 3 --lr 8e-4
run opp-pc96x2 --width 96 --layers 2 --epochs 3 --lr 1e-3
echo done > ~/fow/runs/logs/train-opp14.done
