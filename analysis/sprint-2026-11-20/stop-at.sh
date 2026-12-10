#!/usr/bin/env bash
# Runs on the box: stop a match once it has N games (frees cores when the answer is clear).   stop-at.sh N NAME...
n=$1; shift
for name in "$@"; do
  (
    while ! grep -q "^exit=" ~/fow/runs/logs/arena-$name.log; do
      games=$(ls ~/fow/runs/arena/$name 2>/dev/null | grep -c "^pair")
      if [ "$games" -ge "$n" ]; then
        tmux kill-session -t arena-$name 2>/dev/null
        echo "exit=stopped by hand at $(date -u +%H:%M) after $games games (clear enough; cores needed)" >> ~/fow/runs/logs/arena-$name.log
      fi
      sleep 20
    done
  ) &
done
wait
