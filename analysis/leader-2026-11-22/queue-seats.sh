#!/bin/bash
# After the Greek Gift seat replay: v9 in its own seat (all 144 v9 ladder games), then two other top teams.
cd ~/fow-sprint/repo
D=~/fow-sprint/runs/analysis/leader-2026-11-22
export FOW_ROOT=~/fow-sprint PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 WORKERS=3
until grep -q "^120 of 120" $D/seat-gg.log; do sleep 20; done
../.venv/bin/python $D/seat-replay.py $D/own.jsonl $D/seat-own.jsonl 200 9 0 0.3 > $D/seat-own.log 2>&1
../.venv/bin/python $D/seat-replay.py $D/si.jsonl $D/seat-si.jsonl 60 41 1850 0.3 > $D/seat-si.log 2>&1
../.venv/bin/python $D/seat-replay.py $D/kv.jsonl $D/seat-kv.jsonl 60 33 1850 0.3 > $D/seat-kv.log 2>&1
