#!/bin/bash
# After the clean sparring runs and the belief replays have ended: our own games against strong teams, v10 next
# to v10 with the three-ply hidden-information solve (the solve given its own time on top: scale 1.67 with a
# 0.4 share leaves the main search what v10 has), each choice judged on the true board.
while pgrep -f queue-spar-clean.sh > /dev/null || pgrep -f "leader-2026-11-22/temper.py" > /dev/null; do /bin/sleep 20; done
cd ~/fow-sprint/repo
export FOW_SEARCH_LIBRARY=$HOME/fow-sprint/libs/s3/libfowsearch.dylib PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 WORKERS=4
A=$HOME/fow-sprint/runs/analysis/leader-2026-11-22
../.venv/bin/python $A/seat-multi.py $A/own.jsonl $A/multi-solve.jsonl 64 9 1850 0.3 "v10:guide.weight_strength=0;s1:guide.weight_strength=0,solve=1,scale=1.67;s1w:guide.weight_strength=0,solve=1,solve_particles=256,solve_share=0.6,scale=2.5" > $HOME/fow-sprint/runs/logs/multi-solve.log 2>&1
../.venv/bin/python $A/seat-multi-read.py $A/multi-solve.jsonl >> $HOME/fow-sprint/runs/logs/multi-solve.log 2>&1
