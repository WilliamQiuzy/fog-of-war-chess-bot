#!/usr/bin/env bash
# Runs on the box (library k17) once belief-where.py is done: v8b in the 360 strong-team seats with the trust in a
# hidden check split by kind as the archive has it (out of the fog 33%, checker was in view 10%, with a capture 10%),
# with a flat lower trust for comparison, and the whole next candidate (split trust + castling factor + fading prior).
cd ~/fow/repo
while pgrep -f "[b]elief-where.py" > /dev/null; do sleep 15; done
V8B="aversion=3,tt_megabytes=64,null_reduction=2,late_reduction=1,belief_particles=40000,prior_eval_strength=0.75,prior_floor=0.05,prior_check_weight=0.4,partial_second=1,prior_threads=1,eval=4,unaware=0.3,deepen_fraction=0.15"
run() { PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 FOW_SEARCH_LIBRARY=$HOME/fow/libs/k17/libfowsearch-popcnt.so WORKERS=${WORKERS:-22} ~/fow/.venv/bin/python ~/fow/runs/logs/seat-detail.py \
  ~/fow/runs/logs/seat-material-1.sample.json 0.45 ~/fow/runs/logs/seat-detail-$1.json "$V8B,$2" > ~/fow/runs/logs/seat-detail-$1.log 2>&1; }
run split "trust=0.33,trust_seen=0.1,trust_capture=0.1" &
run trust015 "trust=0.15" &
run v9a "trust=0.33,trust_seen=0.1,trust_capture=0.1,prior_castle_weight=12,prior_fade=1" &
wait
cd ~/fow; .venv/bin/python runs/logs/seat-style.py runs/logs/seat-detail-1.json runs/logs/seat-detail-split.json runs/logs/seat-detail-trust015.json runs/logs/seat-detail-v9a.json > runs/logs/seat-trust.txt 2>&1
for n in 1 split trust015 v9a; do echo "== $n"; .venv/bin/python runs/logs/seat-balance.py runs/logs/seat-detail-$n.json; done >> runs/logs/seat-trust.txt 2>&1
echo done > ~/fow/runs/logs/seat-trust.done
