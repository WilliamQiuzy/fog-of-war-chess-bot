#!/bin/bash
# Run on the box when a run is over (or to take a look while it runs): copies everything but the
# shards from /dev/shm to ~/fow-sprint/runs/rl-NAME and prints the report.
#   box-collect.sh NAME
set -euo pipefail
NAME="${1:?usage: box-collect.sh NAME}"
ROOT="$HOME/fow-sprint"
mkdir -p "$ROOT/runs/rl-$NAME"
rsync -a --exclude shards --exclude 'state.pt' "/dev/shm/rl/$NAME/" "$ROOT/runs/rl-$NAME/"
cp "$ROOT/runs/logs/rl-$NAME.log" "$ROOT/runs/logs/judge-$NAME.log" "$ROOT/runs/rl-$NAME/" 2>/dev/null || true
cd "$ROOT/repo" && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. "$ROOT/.venv/bin/python" -m sprint.rl.report --run "$ROOT/runs/rl-$NAME" --mark 100
