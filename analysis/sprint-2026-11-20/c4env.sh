# Sourced by queue scripts on the box: the candidate (v3 network, c3 options, eval-v1) on library k2.
K2="env FOW_SEARCH_LIBRARY=$HOME/fow/libs/k2/libfowsearch-popcnt.so"
BOT="python -m sprint.bot.hybrid_bot --checkpoint $HOME/fow/runs/box-v3-risk-128x10/ckpt-best.pt --seed {seed} --variety 6"
OPTS="--option risk_rule=2 --option loss_tolerance=0 --option risk_strength=1 --option prior_bonus=0.15"
EVAL="--eval-weights $HOME/fow/runs/eval-v1/eval.json"
C4="$K2 $BOT $EVAL $OPTS"
wait_for() { while ! grep -q "^exit=" ~/fow/runs/logs/arena-$1.log; do sleep 10; done; }
fast() { FOW_WORKERS=${WORKERS:-12} FOW_BASE=90 FOW_INCREMENT=1 bash sprint/box/match.sh "$@"; }
real() { FOW_WORKERS=${WORKERS:-12} bash sprint/box/match.sh "$@"; }
