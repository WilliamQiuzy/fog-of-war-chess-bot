#!/usr/bin/env bash
# Runs on the box: rebuild the dataset with the per-move losing label, then train the first network with a risk head.
set -euo pipefail
cd ~/fow/repo
export PYTHONDONTWRITEBYTECODE=1
nice -n 15 ../.venv/bin/python -m sprint.data.build_dataset --replays ~/fow/data/replays --out ~/fow/data/dataset \
  --workers 48 --include-open > ~/fow/runs/logs/build-dataset-v3.log 2>&1
CUDA_VISIBLE_DEVICES=1 ../.venv/bin/python -m sprint.train.train --data ~/fow/data/dataset --out ~/fow/runs/box-v3-risk-128x10 \
  --leaderboard ~/fow/data/leaderboard-20261119T2223Z.json --channels 128 --blocks 10 --batch 2048 --steps 30000 \
  --eval-every 2000 --log-every 200 > ~/fow/runs/logs/train-box-v3-risk-128x10.log 2>&1
