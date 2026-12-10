#!/usr/bin/env bash
# Runs on the box (library k19) after belief-grid9: v8b in the 360 strong-team seats with the learned opponent model
# in its belief (opp-f), against the hand-written model with the castling factor.
cd ~/fow/repo
while [ ! -f ~/fow/runs/logs/belief-grid9.done ]; do sleep 15; done
V8B="aversion=3,tt_megabytes=64,null_reduction=2,late_reduction=1,belief_particles=40000,prior_eval_strength=0.75,prior_floor=0.05,prior_check_weight=0.4,partial_second=1,prior_threads=1,eval=4,unaware=0.3,deepen_fraction=0.15,prior_castle_weight=12"
run() { name=$1; net=$2; extra=$3; OPPNET=$net PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 FOW_SEARCH_LIBRARY=$HOME/fow/libs/k19/libfowsearch-popcnt.so WORKERS=${WORKERS:-30} ~/fow/.venv/bin/python ~/fow/runs/logs/seat-detail.py \
  ~/fow/runs/logs/seat-material-1.sample.json 0.45 ~/fow/runs/logs/seat-detail-$name.json "$V8B$extra" > ~/fow/runs/logs/seat-detail-$name.log 2>&1; }
run hand "" "" &
run netf $HOME/fow/runs/opp-f/opp.bin "" &
run netf-av2 $HOME/fow/runs/opp-f/opp.bin ",aversion=2" &
wait
cd ~/fow
{ .venv/bin/python runs/logs/seat-style.py runs/logs/seat-detail-hand.json runs/logs/seat-detail-netf.json runs/logs/seat-detail-netf-av2.json
  for n in hand netf netf-av2; do echo "== $n"; .venv/bin/python runs/logs/seat-balance.py runs/logs/seat-detail-$n.json; done
  .venv/bin/python runs/logs/seat-held.py runs/logs/seat-detail-hand.json runs/logs/seat-detail-netf.json; } > runs/logs/seat-net.txt 2>&1
echo done > ~/fow/runs/logs/seat-net.done
