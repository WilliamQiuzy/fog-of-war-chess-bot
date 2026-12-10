#!/bin/bash
# One sparring run after the other, nothing else on the machine: v10 and then v10 with the possibility term,
# each against v10 whose belief is replaced by the truth before 6% of its moves, same seeds.
cd ~/fow-sprint/repo
export FOW_SEARCH_LIBRARY=$HOME/fow-sprint/libs/s3/libfowsearch.dylib PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 WORKERS=4 SCALE=0.2
S=$HOME/fow-sprint/runs/analysis/spar-2026-11-22/spar.py
L=$HOME/fow-sprint/runs/logs
../.venv/bin/python $S v10-s06c 60 700000 0.06 "guide.weight_strength=0" "guide.weight_strength=0" > $L/spar-v10-s06c.log 2>&1
../.venv/bin/python $S p1-s06c 60 700000 0.06 "guide.weight_strength=0,hang_possible=0.3,hang_possible_queen=2" "guide.weight_strength=0" > $L/spar-p1-s06c.log 2>&1
