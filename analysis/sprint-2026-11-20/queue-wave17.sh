#!/usr/bin/env bash
# Runs on the box (library k15), next to the seat replay: two dials of v8b that the seat metric favours, against v8b.
#  av4: aversion 4 instead of 3.   rs15: the unseen-loss term at 1.5 instead of 1.
set -euo pipefail
cd ~/fow/repo
source ~/fow/runs/logs/c16env.sh
fast v8b-av4 120000 200 "$V8BF --option aversion=4" "$V8BF" &
fast v8b-rs15 121000 200 "${V8BF/risk_strength=1 /risk_strength=1.5 }" "$V8BF" &
wait
