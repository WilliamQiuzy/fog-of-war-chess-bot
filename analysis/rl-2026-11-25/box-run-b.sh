#!/bin/bash
# Run on the box: starts the learner (with its actors) and the judge of a moving-anchor run that
# continues run a's last policy, each in its own tmux session, and returns at once.  The run lives
# in /dev/shm; keeper.sh copies it to ~/fow-sprint/runs/rl-NAME every five minutes.
#   box-run-b.sh NAME
# Environment (defaults in brackets): ANCHOR_EVERY [100], HOURS [2.5], ROWS [400000], ACTORS [44],
# ENVS [256], ACTOR_DEVICES [cuda:1], LEARNER_DEVICE [cuda:0], ACTOR_CPUS [0-43], LEARNER_CPUS
# [44-47], JUDGE_CPUS [48-95], JUDGE_WORKERS [12], EXTRA (more learner arguments).
set -euo pipefail
NAME="${1:?usage: box-run-b.sh NAME}"
ROOT="$HOME/fow-sprint"
RUN="/dev/shm/rl/$NAME"
PY="$ROOT/.venv/bin/python"
if [ -e "$RUN" ]; then echo "$RUN exists; pick another name" >&2; exit 2; fi
START="$ROOT/runs/rl-a/policy/snap-000545.pt"
IMITATION="$ROOT/runs/box-v3-risk-128x10/ckpt-best.pt"
SEEDS=("$ROOT"/runs/rl-a/policy/snap-*.pt)
[ -f "$START" ] && [ -f "$IMITATION" ] || { echo "missing $START or $IMITATION" >&2; exit 2; }
[ "${#SEEDS[@]}" -eq 56 ] || { echo "expected run a's 56 snapshots, found ${#SEEDS[@]}" >&2; exit 2; }
mkdir -p "$RUN" "$ROOT/runs/logs"

OPTS="--option aversion=3 --option belief_particles=40000 --option deepen_fraction=0.15 --option late_reduction=1 --option loss_tolerance=0 --option null_reduction=2 --option partial_second=1 --option prior_bonus=0.15 --option prior_check_weight=0.4 --option prior_eval_strength=0.75 --option prior_floor=0.05 --option prior_threads=4 --option risk_rule=2 --option risk_strength=1 --option tt_megabytes=64 --option unaware=0.3"
# The judge: v10 (v9 + guide weight_strength=0) at a fixed second a move, exactly as in run a.
V10="python -m sprint.bot.hybrid_bot --checkpoint $ROOT/runs/box-v3-risk-128x10/ckpt-best.pt --seed {seed} --variety 6 --book {pair} $OPTS --option time_share=0 --option time_base=1 --option time_cap=1 --eval-weights $ROOT/runs/eval-v4/eval.json --opponent-net $ROOT/runs/opp-a/opp.bin --guide weight_strength=0"

printf -v LEARN '%q ' env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$ROOT/repo" taskset -c "${LEARNER_CPUS:-44-47}" \
  "$PY" -m sprint.rl.learner --run "$RUN" --start "$START" --imitation "$IMITATION" \
  --anchor-every "${ANCHOR_EVERY:-100}" --seed-pool "${SEEDS[@]}" --device "${LEARNER_DEVICE:-cuda:0}" \
  --actors "${ACTORS:-44}" --envs "${ENVS:-256}" --actor-devices "${ACTOR_DEVICES:-cuda:1}" \
  --actor-cpus "${ACTOR_CPUS:-0-43}" --rows "${ROWS:-400000}" --hours "${HOURS:-2.5}" ${EXTRA:-}
printf -v JUDGE '%q ' env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$ROOT/repo" taskset -c "${JUDGE_CPUS:-48-95}" \
  "$PY" -m sprint.rl.judge --run "$RUN" --opponent "$V10" --workers "${JUDGE_WORKERS:-12}" --modes greedy
printf '%s\n' "$V10" > "$RUN/judge-opponent.txt"
tmux new-session -d -s "rl-$NAME" "cd $ROOT/repo && $LEARN > $ROOT/runs/logs/rl-$NAME.log 2>&1; echo exit=\$? >> $ROOT/runs/logs/rl-$NAME.log"
tmux new-session -d -s "judge-$NAME" "cd $ROOT/repo && $JUDGE > $ROOT/runs/logs/judge-$NAME.log 2>&1; echo exit=\$? >> $ROOT/runs/logs/judge-$NAME.log"
echo "started rl-$NAME and judge-$NAME -> $RUN; logs $ROOT/runs/logs/{rl,judge}-$NAME.log"
