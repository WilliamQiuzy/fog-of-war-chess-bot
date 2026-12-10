#!/bin/bash
# Run on the box after box-push.sh: links the Python environment, builds the rules engine and the
# search library the judge's bot needs, runs the training code's tests, and prints what the machine has.
set -euo pipefail
cd ~/fow-sprint
ln -sfn ~/fow/.venv .venv
(cd repo/sprint/engine && ./build.sh)
(cd repo/sprint/search && ./build.sh)
cd repo
PYTHONDONTWRITEBYTECODE=1 ../.venv/bin/python -c "
import torch, chess, numpy
from sprint.search import pywrap
pywrap.load_library()
print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.device_count(), '| library', pywrap.loaded_libraries())"
PYTHONDONTWRITEBYTECODE=1 ../.venv/bin/python -m pytest sprint/tests/test_rl_game.py sprint/tests/test_rl_moves.py \
  sprint/tests/test_rl_punisher.py sprint/tests/test_rl_ppo.py sprint/tests/test_rl_actor.py sprint/tests/test_rl_judge.py \
  -q -p no:cacheprovider 2>&1 | tail -3
nproc; free -g | sed -n 2p; df -h ~ /dev/shm | tail -2
lscpu | grep -E 'Model name|Thread|Core|Socket|NUMA node[0-9]'
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
