# Sourced by queue scripts on the box: the candidate (v3 network, c3 options, eval-v1) on library k6,
# both bots of a game opening with the same book line so that no game is played twice.
LIB="env FOW_SEARCH_LIBRARY=$HOME/fow/libs/k6/libfowsearch-popcnt.so"
BOT="python -m sprint.bot.hybrid_bot --checkpoint $HOME/fow/runs/box-v3-risk-128x10/ckpt-best.pt --seed {seed} --variety 6 --book {pair}"
OPTS="--option risk_rule=2 --option loss_tolerance=0 --option risk_strength=1 --option prior_bonus=0.15"
EVAL="--eval-weights $HOME/fow/runs/eval-v1/eval.json"
C4="$LIB $BOT $EVAL $OPTS"
wait_for() { while ! grep -q "^exit=" ~/fow/runs/logs/arena-$1.log; do sleep 10; done; }
fast() { FOW_WORKERS=${WORKERS:-12} FOW_BASE=90 FOW_INCREMENT=1 bash sprint/box/match.sh "$@"; }
# The time control is spelled out: the tmux server may have been started by a 90+1 match and hand its
# environment to every later session.
real() { FOW_WORKERS=${WORKERS:-12} FOW_BASE=180 FOW_INCREMENT=2 bash sprint/box/match.sh "$@"; }
C6="$C4 --option belief_particles=60000 --option aversion=2 --option tt_megabytes=64 --option null_reduction=2 --option late_reduction=1"
