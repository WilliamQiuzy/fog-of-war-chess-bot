#!/bin/bash
# Run on the box: one paired-colour match of v10 with a trained policy as its move prior (bot A)
# against v10 as it is (bot B), in its own tmux session; returns at once.
#   inside.sh NAME POLICY_CHECKPOINT [PAIRS=300] [SEED_BASE=910000]
# 90+1 with the time plan halved, as in the matches that decided v10.  Environment: WORKERS [40]
# games at once, EXTRA_A (more arguments for bot A).
set -euo pipefail
NAME="${1:?usage: inside.sh NAME POLICY_CHECKPOINT [PAIRS] [SEED_BASE]}"
POLICY="${2:?policy checkpoint}"
PAIRS="${3:-300}"
SEED_BASE="${4:-910000}"
ROOT="$HOME/fow-sprint"
OUT="$ROOT/runs/arena-rl/$NAME"
LOG="$ROOT/runs/logs/arena-$NAME.log"
if [ -e "$OUT" ]; then echo "$OUT exists; pick another name" >&2; exit 2; fi
[ -f "$POLICY" ] || { echo "no such checkpoint: $POLICY" >&2; exit 2; }
mkdir -p "$ROOT/runs/arena-rl" "$ROOT/runs/logs"

OPTS="--option aversion=3 --option belief_particles=40000 --option deepen_fraction=0.15 --option late_reduction=1 --option loss_tolerance=0 --option null_reduction=2 --option partial_second=1 --option prior_bonus=0.15 --option prior_check_weight=0.4 --option prior_eval_strength=0.75 --option prior_floor=0.05 --option prior_threads=4 --option risk_rule=2 --option risk_strength=1 --option tt_megabytes=64 --option unaware=0.3"
HALF="--option time_share=0.05 --option time_base=0.6 --option time_cap=6"
V10="python -m sprint.bot.hybrid_bot --checkpoint $ROOT/runs/box-v3-risk-128x10/ckpt-best.pt --seed {seed} --variety 6 --book {pair} $OPTS $HALF --eval-weights $ROOT/runs/eval-v4/eval.json --opponent-net $ROOT/runs/opp-a/opp.bin --guide weight_strength=0"
A="$V10 --policy-checkpoint $POLICY ${EXTRA_A:-}"

printf -v RUN '%q ' env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  "$ROOT/.venv/bin/python" -m sprint.arena.local --a "$A" --b "$V10" --pairs "$PAIRS" --base 90 --increment 1 \
  --workers "${WORKERS:-40}" --seed-base "$SEED_BASE" --out "$OUT"
tmux new-session -d -s "arena-$NAME" "cd $ROOT/repo && $RUN > $LOG 2>&1; echo exit=\$? >> $LOG"
echo "started arena-$NAME ($PAIRS pairs, ${WORKERS:-40} at once, 90+1) -> $OUT; log $LOG"
