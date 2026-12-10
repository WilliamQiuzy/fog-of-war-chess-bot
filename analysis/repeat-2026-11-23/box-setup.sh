#!/bin/bash
# Run on the box after box-push.sh has copied the files: links the Python environment and the replay
# archive into the ~/fow-sprint mirror, builds the search library from the copied sources, and a private
# copy with the full-information oracle (calib-2026-11-23/native/oracle.cpp) for the offline judge.
set -euo pipefail
cd ~/fow-sprint
ln -sfn ~/fow/.venv .venv
ln -sfn ~/fow/data/replays data/replays
(cd repo/sprint/engine && ./build.sh)
(cd repo/sprint/search && ./build.sh)
cd repo/sprint/search
c++ -O2 -std=c++17 -fPIC -pthread -mpopcnt -I. -shared ../engine/fow.cpp attacks.cpp particles.cpp belief.cpp recover.cpp features.cpp eval.cpp \
  material.cpp oppnet.cpp alphabeta.cpp search.cpp solve.cpp search_report.cpp capi.cpp ~/fow-sprint/runs/analysis/calib-2026-11-23/native/oracle.cpp \
  -o ~/fow-sprint/libs/s5/libfowsearch.so
cd ~/fow-sprint/repo
PYTHONDONTWRITEBYTECODE=1 ../.venv/bin/python -c "
import torch, chess, numpy
from sprint.search import pywrap
pywrap.load_library()
print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.device_count(), '| library', pywrap.loaded_libraries())"
nproc; free -g | sed -n 2p; df -h ~ | tail -1; ls ~/fow/data/replays | wc -l
