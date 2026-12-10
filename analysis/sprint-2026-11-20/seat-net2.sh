#!/usr/bin/env bash
# Runs on the box (library k21, wide-vector copy) once the 90+1 matches of v9n are over: the learned opponent model
# (opp-a) in the 360 strong-team seats, alone and also answering "what does the opponent do about a check it cannot
# see" for the search (reply_net) at two weights; then what a smaller or larger particle cap does to the belief.
cd ~/fow/repo
for m in v9n-b v9n-live-b v9n-net-b; do while ! grep -q "^exit=" ~/fow/runs/logs/arena-$m.log; do sleep 20; done; done
V8B="aversion=3,tt_megabytes=64,null_reduction=2,late_reduction=1,belief_particles=40000,prior_eval_strength=0.75,prior_floor=0.05,prior_check_weight=0.4,partial_second=1,prior_threads=1,eval=4,unaware=0.3,deepen_fraction=0.15,prior_castle_weight=12"
run() { name=$1; extra=$2; OPPNET=$HOME/fow/runs/opp-a/opp.bin PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 FOW_SEARCH_LIBRARY=$HOME/fow/libs/k21/libfowsearch-avx2.so WORKERS=${WORKERS:-22} ~/fow/.venv/bin/python ~/fow/runs/logs/seat-detail.py \
  ~/fow/runs/logs/seat-material-1.sample.json 0.45 ~/fow/runs/logs/seat-detail-$name.json "$V8B$extra" > ~/fow/runs/logs/seat-detail-$name.log 2>&1; }
run neta "" &
run neta-reply03 ",reply_net=1" &
run neta-reply07 ",reply_net=1,trust=0.7" &
wait
cd ~/fow
{ .venv/bin/python runs/logs/seat-style.py runs/logs/seat-detail-hand.json runs/logs/seat-detail-neta.json runs/logs/seat-detail-neta-reply03.json runs/logs/seat-detail-neta-reply07.json
  for n in neta neta-reply03 neta-reply07; do echo "== $n"; .venv/bin/python runs/logs/seat-balance.py runs/logs/seat-detail-$n.json; done
  .venv/bin/python runs/logs/seat-share.py runs/logs/seat-detail-neta.json
  .venv/bin/python runs/logs/seat-teams.py runs/logs/seat-detail-hand.json runs/logs/seat-detail-neta.json; } > runs/logs/seat-net2.txt 2>&1
echo done > ~/fow/runs/logs/seat-net2.done
# second stage: with a sharper belief, fewer particles in the search set may cover as much and leave time for depth;
# and a stronger aversion.
cd ~/fow/repo
run neta-msp800 ",max_search_particles=800" &
run neta-msp1200 ",max_search_particles=1200" &
run neta-av4 ",aversion=4" &
wait
cd ~/fow
{ .venv/bin/python runs/logs/seat-style.py runs/logs/seat-detail-neta.json runs/logs/seat-detail-neta-msp800.json runs/logs/seat-detail-neta-msp1200.json runs/logs/seat-detail-neta-av4.json
  for n in neta-msp800 neta-msp1200 neta-av4; do echo "== $n"; .venv/bin/python runs/logs/seat-balance.py runs/logs/seat-detail-$n.json; done; } > runs/logs/seat-net3.txt 2>&1
echo done > ~/fow/runs/logs/seat-net3.done
cd ~/fow/repo
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 FOW_SEARCH_LIBRARY=$HOME/fow/libs/k21/libfowsearch-avx2.so EVAL=4 WORKERS=22
BASE="prior_threads=1 prior_eval_strength=0.75 prior_check_weight=0.4 prior_castle_weight=12 prior_floor=0.05"
bel() { label=$1; net=$2; shift 2; OPPNET=$HOME/fow/runs/$net/opp.bin ~/fow/.venv/bin/python ~/fow/runs/logs/belief-teams.py 40 1850 "$label" $BASE "$@" > ~/fow/runs/logs/belief-grid10-$label.log 2>&1; }
bel net-a-20k opp-a max_particles=20000 &
bel net-a-80k opp-a max_particles=80000 &
bel net-a-40k opp-a max_particles=40000 &
wait
# a larger share of the uniform guess protects against the moves the model finds unlikely: what it does to the tail
BASE="prior_threads=1 prior_eval_strength=0.75 prior_check_weight=0.4 prior_castle_weight=12 max_particles=40000"
bel net-a-floor10 opp-a prior_floor=0.1 &
bel net-a-floor20 opp-a prior_floor=0.2 &
bel net-a-floor35 opp-a prior_floor=0.35 &
wait
echo done > ~/fow/runs/logs/belief-grid10.done
