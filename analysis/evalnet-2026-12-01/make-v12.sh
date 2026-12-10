#!/bin/bash
# Builds a candidate upload from the working tree: v11's settings (v10's options, no square prior,
# the Black set-up), plus an evaluation net unless NET_NAME is "-", plus whatever else is given.
#   make-v12.sh OUT_NAME NET_NAME [extra package_bot arguments, e.g. --option value_center=1]
# e.g. make-v12.sh hybrid-v12a-v3net-eval4-oppa-slav-netg1 g1 --option net_margin=400 --option net_max_particles=400
#      make-v12.sh hybrid-v12b-v3net-eval4-oppa-slav-centre - --option value_center=1
# The ZIP and its manifest land in ~/fow-sprint/dist; nothing is uploaded.
set -euo pipefail
NAME="${1:?usage: make-v12.sh OUT_NAME NET_NAME [arguments]}"; NET="${2:?net name}"; shift 2
ROOT="$HOME/fow-sprint"
OPTIONS=()
for option in aversion=3 belief_particles=40000 deepen_fraction=0.15 late_reduction=1 loss_tolerance=0 null_reduction=2 \
    partial_second=1 prior_bonus=0.15 prior_check_weight=0.4 prior_eval_strength=0.75 prior_floor=0.05 prior_threads=4 \
    risk_rule=2 risk_strength=1 time_base=1.2 time_cap=12 time_share=0.05 tt_megabytes=64 unaware=0.3; do
  OPTIONS+=(--option "$option")
done
NET_ARGS=()
if [ "$NET" != "-" ]; then NET_ARGS=(--eval-net "$ROOT/runs/evalnet/evalnet-$NET/net.bin"); fi
cd "$ROOT/repo"
PYTHONDONTWRITEBYTECODE=1 "$ROOT/.venv/bin/python" -m sprint.box.package_bot --kind hybrid \
  --checkpoint "$ROOT/runs/box-v3-risk-128x10/ckpt-best.pt" --out "$ROOT/dist/$NAME.zip" --variety 6 "${OPTIONS[@]}" \
  --eval-weights "$ROOT/runs/eval-v4/eval.json" --opponent-net "$ROOT/runs/opp-a/opp.bin" --guide weight_strength=0 \
  --repertoire slav ${NET_ARGS[@]+"${NET_ARGS[@]}"} "$@"
