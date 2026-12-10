#!/bin/bash
# Run on the box: how fast the truth labels come with every core busy.  box-speed.sh DEPTH [GAMES=352] [WORKERS=88]
# build_truth.py itself on the newest GAMES games in shards of 4 (so that all workers run at once); prints the
# positions a second of the whole machine and what that makes in 40 minutes.  Output in /dev/shm, removed after.
set -uo pipefail
DEPTH="${1:?usage: box-speed.sh DEPTH [GAMES] [WORKERS]}"; GAMES="${2:-352}"; WORKERS="${3:-88}"
R="$HOME/fow-sprint"; A="$R/runs/analysis/train-2026-12-04"; O="/dev/shm/truth-speed-$DEPTH"
cd "$R/repo" || exit 1
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 PATH="$R/.venv/bin:$PATH"
export TRUTH_GAMES="$GAMES" TRUTH_DEPTH="$DEPTH" TRUTH_NODES=0 TRUTH_TEST="$R/data/ladder/games"
rm -rf "$O"
python - "$A" "$R/data/replays" "$O" "$(ls "$R"/data/leaderboard-*.json | tail -n 1)" "$WORKERS" > "/dev/shm/speed-$DEPTH.log" 2>&1 <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import build_truth
build_truth.GAMES_A_SHARD = 4
sys.argv = sys.argv[1:]
build_truth.main()
PY
echo "exit=$?"
python - "/dev/shm/speed-$DEPTH.log" "$WORKERS" "$DEPTH" <<'PY'
import re, sys
rows = [re.search(r"(\d+) games, (\d+) positions in (\d+) s", line) for line in open(sys.argv[1])]
rows = [(int(m.group(2)), int(m.group(3))) for m in rows if m]
lines = open(sys.argv[1]).read().splitlines()
print(lines[0] if lines else "no output")
positions, seconds = sum(p for p, _ in rows), sum(s for _, s in rows)
if seconds:
    rate = positions / seconds * int(sys.argv[2])
    print(f"depth {sys.argv[3]}: {len(rows)} shards, {positions} positions, {1000 * seconds / positions:.0f} ms a position and worker,"
          f" {rate:.0f} positions a second on {sys.argv[2]} workers = {rate * 2400 / 1e6:.2f} M in 40 minutes")
print(lines[-1] if lines else "")
PY
rm -rf "$O"
