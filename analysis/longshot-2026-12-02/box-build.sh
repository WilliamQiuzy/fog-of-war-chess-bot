#!/bin/bash
# Run on the box after a push of the worktree: builds both libraries and runs the suites that
# cover the solver, the search's choice and the bots.  One line per step; logs under runs/logs/.
set -uo pipefail
ROOT="$HOME/fow-sprint"; LOGS="$ROOT/runs/logs"
export PATH="$ROOT/.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
cd "$ROOT" || exit 1
mkdir -p "$LOGS"
{ (cd repo/sprint/engine && ./build.sh) && (cd repo/sprint/search && ./build.sh); } > "$LOGS/longshot-build.log" 2>&1
echo "libraries exit=$? ($(grep -c '^built' "$LOGS/longshot-build.log") built; warnings: $(grep -c 'warning' "$LOGS/longshot-build.log"))"
(cd repo && python -m pytest sprint/tests/test_search_solve.py sprint/tests/test_search_choose.py sprint/tests/test_search_standing.py \
    sprint/tests/test_search_oppnet.py sprint/tests/test_search_bot.py sprint/tests/test_hybrid_bot.py -q -p no:cacheprovider) > "$LOGS/longshot-tests.log" 2>&1
echo "tests exit=$? ($(tail -n 1 "$LOGS/longshot-tests.log"))"
grep -E "^FAILED|^ERROR" "$LOGS/longshot-tests.log" | head -n 10
