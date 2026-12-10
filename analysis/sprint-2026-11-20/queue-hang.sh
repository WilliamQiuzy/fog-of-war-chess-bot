#!/usr/bin/env bash
# Runs on the box: once the dataset rebuild (material-at-risk label) is over, encode the newest shard too
# and train the first network with a hang head.
set -euo pipefail
cd ~/fow/repo
export PYTHONDONTWRITEBYTECODE=1
while ! grep -q "^exit=" ~/fow/runs/logs/build-dataset-v4.log; do sleep 10; done
nice -n 10 ../.venv/bin/python -m sprint.data.build_dataset --replays ~/fow/data/replays --out ~/fow/data/dataset \
  --workers 8 --include-open > ~/fow/runs/logs/build-dataset-v4-open.log 2>&1
CUDA_VISIBLE_DEVICES=0 ../.venv/bin/python -m sprint.train.train --data ~/fow/data/dataset --out ~/fow/runs/box-v4-hang-128x10 \
  --leaderboard ~/fow/data/leaderboard-20261119T2223Z.json --channels 128 --blocks 10 --batch 2048 --steps 30000 \
  --eval-every 2000 --log-every 200 > ~/fow/runs/logs/train-box-v4-hang-128x10.log 2>&1
