#!/usr/bin/env bash
# Local: wait until every named box match log ends in "exit=", then print tallies and summaries.
# A dropped ssh connection only costs one poll.   wait-matches.sh NAME...
S="$(cd "$(dirname "$0")" && pwd)"
logs=""
for name in "$@"; do logs="$logs ~/fow/runs/logs/arena-$name.log"; done
until "$S/box" "for f in $logs; do grep -q '^exit=' \$f || exit 1; done" 2>/dev/null; do sleep 60; done
"$S/box" "date -u +%H:%M:%S; ~/fow/.venv/bin/python ~/fow/runs/logs/match-show.py $*; ~/fow/.venv/bin/python ~/fow/runs/logs/tally.py $* 2>/dev/null; tmux ls | cut -c1-48"
