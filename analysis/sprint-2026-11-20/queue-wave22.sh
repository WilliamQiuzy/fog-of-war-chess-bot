#!/usr/bin/env bash
# Runs on the box (library k24, wide-vector copy), with the machine no longer overloaded: v9 (v8b + opp-a) at the real
# 180+2 against v7 (what is on the ladder) and against v8b, on fresh seeds - cleaner numbers than the first runs,
# which shared the box with a hundred other processes.
set -euo pipefail
cd ~/fow/repo
source ~/fow/runs/logs/c21env.sh
V9="--opponent-net $HOME/fow/runs/opp-a/opp.bin"
WORKERS=22 real v9full2-b 160000 120 "$V8B $V9" "$C7B" &
WORKERS=22 real v9-v8full-b 161000 120 "$V8B $V9" "$V8B" &
wait
