#!/usr/bin/env bash
# Run on the Mac. Copies code and the replay archive to the training box, or pulls results back.
#   sprint/box/sync.sh user@host push     # code + replays + leaderboard snapshots -> box
#   sprint/box/sync.sh user@host pull     # runs/ (checkpoints, metrics) -> Mac
# Nothing is ever deleted on either side.
set -euo pipefail

HOST="${1:?usage: sync.sh user@host [push|pull]}"
MODE="${2:-push}"
LOCAL="${FOW_LOCAL:-$HOME/fow-sprint}"
REMOTE="${FOW_REMOTE:-fow}"

case "$MODE" in
  push)
    rsync -az --exclude '.git' --exclude '__pycache__' --exclude '.pytest_cache' --exclude 'artifacts' \
      "$LOCAL/repo/" "$HOST:$REMOTE/repo/"
    rsync -az --exclude 'fetch.log' "$LOCAL/data/replays/" "$HOST:$REMOTE/data/replays/"
    rsync -az "$LOCAL"/data/leaderboard-*.json "$HOST:$REMOTE/data/"
    ;;
  pull)
    mkdir -p "$LOCAL/runs"
    rsync -az "$HOST:$REMOTE/runs/" "$LOCAL/runs/"
    ;;
  *)
    echo "unknown mode: $MODE" >&2
    exit 2
    ;;
esac
