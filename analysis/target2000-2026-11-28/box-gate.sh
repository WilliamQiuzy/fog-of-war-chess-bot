#!/bin/bash
# Run on the box inside tmux: the gate for v11 (v10 + the Black set-up).
#   box-gate.sh [PACKAGE_PAIRS=40] [MAIN_PAIRS=600]
# 1. tree: links the Python environment, builds both libraries, runs the bots' tests;
# 2. packages: the live ZIP and the candidate, unpacked and built by their own build.sh (library + self-test);
# 3. package match: the two uploads as they are, 180+2, no book -- does the candidate run clean on Linux;
# 4. main match: the tree's code with v10's settings at 90+1 with the time plan halved (the arena's depth
#    mix), White's first two moves from the book, Black opening on its own; A = B + --repertoire slav.
# Each step has its own log under runs/logs and a line in runs/logs/t2000-steps.log; the file
# runs/logs/t2000-DONE appears at the end.  WORKERS [40] games at once.  Nothing here stops the box.
set -uo pipefail
PKG_PAIRS="${1:-40}"; MAIN_PAIRS="${2:-600}"
ROOT="$HOME/fow-sprint"
HERE="$ROOT/runs/analysis/target2000-2026-11-28"
LOGS="$ROOT/runs/logs"; ARENA="$ROOT/runs/arena-t2000"; PKG="$ROOT/pkg"
STEPS="$LOGS/t2000-steps.log"
mkdir -p "$LOGS" "$ARENA" "$PKG"
rm -f "$LOGS/t2000-DONE"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
step() { echo "$(date -u +%H:%M:%SZ) $*" >> "$STEPS"; }

cd "$ROOT" || exit 1
ln -sfn "$HOME/fow/.venv" .venv
export PATH="$ROOT/.venv/bin:$PATH"  # the packages start "python3"
step "start: package pairs $PKG_PAIRS, main pairs $MAIN_PAIRS, $(nproc) CPUs"

{ (cd repo/sprint/engine && ./build.sh) && (cd repo/sprint/search && ./build.sh); } > "$LOGS/t2000-build.log" 2>&1
step "tree libraries exit=$?"
(cd repo && python -m pytest sprint/tests/test_search_bot.py sprint/tests/test_hybrid_bot.py -q -p no:cacheprovider) \
  > "$LOGS/t2000-tests.log" 2>&1
step "tree tests exit=$? ($(tail -n 1 "$LOGS/t2000-tests.log"))"

zip_of() {
  case "$1" in
    v10) echo hybrid-v9g-v3net-eval4-oppa.zip ;;
    v11) echo hybrid-v11a-v3net-eval4-oppa-slav.zip ;;
  esac
}
packages=0
for version in v10 v11; do
  rm -rf "${PKG:?}/$version"; mkdir -p "$PKG/$version"
  { sha256sum "$ROOT/dist/$(zip_of "$version")" && python -m zipfile -e "$ROOT/dist/$(zip_of "$version")" "$PKG/$version" \
      && bash "$PKG/$version/build.sh"; } > "$LOGS/t2000-pkg-$version.log" 2>&1
  code=$?; packages=$((packages + code))
  step "package $version build.sh exit=$code ($(grep -h 'self-test' "$LOGS/t2000-pkg-$version.log" | tail -n 1))"
done

# NAME PAIRS BASE INCREMENT SEED_BASE A_COMMAND B_COMMAND
play() {
  local name="$1" out="$ARENA/$1" code
  if [ -e "$out" ]; then step "$name: $out exists, skipped"; return 2; fi
  step "$name started: $2 pairs at $3+$4, ${WORKERS:-40} at once"
  (cd "$ROOT/repo" && python -m sprint.arena.local --a "$6" --b "$7" --pairs "$2" --base "$3" --increment "$4" \
      --workers "${WORKERS:-40}" --seed-base "$5" --out "$out") > "$LOGS/arena-$name.log" 2>&1
  code=$?
  echo "exit=$code" >> "$LOGS/arena-$name.log"
  step "$name exit=$code"
}

if [ "$packages" -eq 0 ]; then
  play pkg-v11-vs-v10 "$PKG_PAIRS" 180 2 1127000 "bash $PKG/v11/run.sh --seed {seed}" "bash $PKG/v10/run.sh --seed {seed}"
else
  step "package match skipped: a package did not build"
fi

OPTS="--option aversion=3 --option belief_particles=40000 --option deepen_fraction=0.15 --option late_reduction=1 --option loss_tolerance=0 --option null_reduction=2 --option partial_second=1 --option prior_bonus=0.15 --option prior_check_weight=0.4 --option prior_eval_strength=0.75 --option prior_floor=0.05 --option prior_threads=4 --option risk_rule=2 --option risk_strength=1 --option tt_megabytes=64 --option unaware=0.3"
HALF="--option time_share=0.05 --option time_base=0.6 --option time_cap=6"
V10="python -m sprint.bot.hybrid_bot --checkpoint $ROOT/runs/box-v3-risk-128x10/ckpt-best.pt --seed {seed} --variety 6 --book {pair} --book-as white $OPTS $HALF --eval-weights $ROOT/runs/eval-v4/eval.json --opponent-net $ROOT/runs/opp-a/opp.bin --guide weight_strength=0"
play main-slav-vs-v10 "$MAIN_PAIRS" 90 1 1128000 "$V10 --repertoire slav" "$V10"

(cd "$ROOT/repo" && python "$ROOT/runs/analysis/rl-2026-11-25/match-health.py" "$ARENA"/*/ \
  && python "$HERE/black-arms.py" "$ARENA"/*/) > "$LOGS/t2000-result.txt" 2>&1
step "DONE"
touch "$LOGS/t2000-DONE"
