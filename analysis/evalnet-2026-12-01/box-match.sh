#!/bin/bash
# Run on the box inside tmux: one mirror match at the arena's depth mix (90+1 with the time plan
# halved; White's first two moves from the book, Black opening on its own) between two variants
# of v10's settings in the tree.
#   box-match.sh NAME PAIRS SEED_BASE "A_EXTRA" ["B_EXTRA"]
# e.g. box-match.sh net-f-vs-v10 600 1201000 "--eval-net $HOME/fow-sprint/runs/evalnet-f/net.bin"
# Replays in runs/arena-net/NAME, log runs/logs/arena-NAME.log (last line exit=N), then the scores
# in runs/logs/score-NAME.txt.  WORKERS [40] games at once.  Nothing here stops the box.
set -uo pipefail
NAME="${1:?usage: box-match.sh NAME PAIRS SEED_BASE A_EXTRA [B_EXTRA]}"; PAIRS="${2:?pairs}"; SEED="${3:?seed base}"
A_EXTRA="${4:-}"; B_EXTRA="${5:-}"
ROOT="$HOME/fow-sprint"; HERE="$ROOT/runs/analysis/evalnet-2026-12-01"; LOGS="$ROOT/runs/logs"; OUT="$ROOT/runs/arena-net/$NAME"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PATH="$ROOT/.venv/bin:$PATH"
mkdir -p "$ROOT/runs/arena-net" "$LOGS"
if [ -e "$OUT" ]; then echo "$OUT exists" >&2; exit 2; fi
OPTS="--option aversion=3 --option belief_particles=40000 --option deepen_fraction=0.15 --option late_reduction=1 --option loss_tolerance=0 --option null_reduction=2 --option partial_second=1 --option prior_bonus=0.15 --option prior_check_weight=0.4 --option prior_eval_strength=0.75 --option prior_floor=0.05 --option prior_threads=4 --option risk_rule=2 --option risk_strength=1 --option tt_megabytes=64 --option unaware=0.3"
HALF="--option time_share=0.05 --option time_base=0.6 --option time_cap=6"
V10="python -m sprint.bot.hybrid_bot --checkpoint $ROOT/runs/box-v3-risk-128x10/ckpt-best.pt --seed {seed} --variety 6 --book {pair} --book-as white $OPTS $HALF --eval-weights $ROOT/runs/eval-v4/eval.json --opponent-net $ROOT/runs/opp-a/opp.bin --guide weight_strength=0"
(cd "$ROOT/repo" && python -m sprint.arena.local --a "$V10 $A_EXTRA" --b "$V10 $B_EXTRA" --pairs "$PAIRS" --base 90 --increment 1 \
    --workers "${WORKERS:-40}" --seed-base "$SEED" --out "$OUT") > "$LOGS/arena-$NAME.log" 2>&1
echo "exit=$?" >> "$LOGS/arena-$NAME.log"
(cd "$ROOT/repo" && python "$ROOT/runs/analysis/rl-2026-11-25/match-health.py" "$OUT" && python "$HERE/match-score.py" "$OUT") \
  > "$LOGS/score-$NAME.txt" 2>&1
