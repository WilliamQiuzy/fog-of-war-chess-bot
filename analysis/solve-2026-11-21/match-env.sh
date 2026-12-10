# Sourced by the match commands of the solve work on the Mac.  The Mac searches about twice as many nodes a
# second as the arena host, so matches run at 90+1 with the time plan halved (base 0.6, cap 6): the node
# budget of a real 180+2 game.  Both bots open with the same book line so that no game is played twice.
#   mac_match NAME SEED_BASE PAIRS "bot A" "bot B"     (FOW_WORKERS games at once, default 4)
ROOT="$HOME/fow-sprint"
LIBDIR="${FOW_LIBDIR:-$ROOT/libs/s3}"
LIB="env FOW_SEARCH_LIBRARY=$LIBDIR/libfowsearch.dylib"
BOT="python -m sprint.bot.hybrid_bot --checkpoint $ROOT/runs/box-v3-risk-128x10/ckpt-best.pt --seed {seed} --variety 6 --book {pair}"
OPTS="--option aversion=3 --option belief_particles=40000 --option deepen_fraction=0.15 --option late_reduction=1 --option loss_tolerance=0 --option null_reduction=2 --option partial_second=1 --option prior_bonus=0.15 --option prior_check_weight=0.4 --option prior_eval_strength=0.75 --option prior_floor=0.05 --option prior_threads=4 --option risk_rule=2 --option risk_strength=1 --option tt_megabytes=64 --option unaware=0.3"
HALF="--option time_share=0.05 --option time_base=0.6 --option time_cap=6"
V9="$LIB $BOT $OPTS $HALF --eval-weights $ROOT/runs/eval-v4/eval.json --opponent-net $ROOT/runs/opp-a/opp.bin"
mac_match() {
  local name="$1" seed="$2" pairs="$3" a="$4" b="$5"
  if [ -e "$ROOT/runs/arena-solve/$name" ]; then echo "runs/arena-solve/$name exists; pick another name" >&2; return 2; fi
  (cd "$ROOT/repo" && "$ROOT/.venv/bin/python" -m sprint.arena.local --a "$a" --b "$b" --pairs "$pairs" --base 90 --increment 1 \
     --workers "${FOW_WORKERS:-4}" --seed-base "$seed" --out "$ROOT/runs/arena-solve/$name" > "$ROOT/runs/logs/arena-$name.log" 2>&1; \
   echo "exit=$?" >> "$ROOT/runs/logs/arena-$name.log")
}
