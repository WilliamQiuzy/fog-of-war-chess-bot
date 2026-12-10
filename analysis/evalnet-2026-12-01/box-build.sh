#!/bin/bash
# Run on the box after a push of the worktree: builds both libraries and runs the suites that
# cover the evaluation net and the bots.  Prints one line per step; logs under runs/logs/net-*.log.
set -uo pipefail
ROOT="$HOME/fow-sprint"; LOGS="$ROOT/runs/logs"
export PATH="$ROOT/.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
cd "$ROOT" || exit 1
{ (cd repo/sprint/engine && ./build.sh) && (cd repo/sprint/search && ./build.sh); } > "$LOGS/net-build.log" 2>&1
echo "libraries exit=$? ($(grep -c '^built' "$LOGS/net-build.log") built; warnings: $(grep -c 'warning' "$LOGS/net-build.log"))"
(cd repo && python -m pytest sprint/tests/test_search_evalnet.py sprint/tests/test_eval_net.py sprint/tests/test_search_features.py \
    sprint/tests/test_search_standing.py sprint/tests/test_search_material.py sprint/tests/test_search_choose.py \
    sprint/tests/test_search_bot.py sprint/tests/test_hybrid_bot.py -q -p no:cacheprovider) > "$LOGS/net-tests.log" 2>&1
echo "tests exit=$? ($(tail -n 1 "$LOGS/net-tests.log"))"
grep -E "^FAILED|^ERROR" "$LOGS/net-tests.log" | head -n 10
