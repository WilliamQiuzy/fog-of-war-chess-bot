#!/bin/bash
# One chunk of the archive's backlog, newest games first: chunk.sh [GAMES=5000] [RATE=3]
# The archive keeps a game as its move list (about 1.2 KB), not as the 27 KB replay the server sends.
# Refuses to start with less than FLOOR_GB (default 20) free on the disk.
games="${1:-5000}"; rate="${2:-3}"; floor="${FLOOR_GB:-20}"
root="$HOME/fow-sprint"
free=$(df -g "$root" | awk 'NR==2 {print $4}')
if [ "$free" -lt "$floor" ]; then echo "only $free GiB free (floor $floor): not fetching"; exit 3; fi
before=$(du -sk "$root/data/replays" | awk '{print $1}')
cd "$root/repo" && PYTHONDONTWRITEBYTECODE=1 "$root/.venv/bin/python" -m sprint.data.fetch_replays \
    --out "$root/data/replays" --rate "$rate" --workers 2 --max-games "$games" >> "$root/runs/train-1204/logs/fetch.log" 2>&1
status=$?
after=$(du -sk "$root/data/replays" | awk '{print $1}')
echo "chunk of $games: exit $status, archive grew $(( (after - before) / 1024 )) MB to $(( after / 1024 )) MB, $(df -g "$root" | awk 'NR==2 {print $4}') GiB free"
tail -n 1 "$root/runs/train-1204/logs/fetch.log" | cut -c1-400
exit $status
