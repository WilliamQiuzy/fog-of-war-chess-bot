#!/usr/bin/env bash
# Runs on the box (library k29, `blind` without the surprise discount): c13 = v9 + blind 2.5 against v9 once more,
# on other openings (the first run was stopped by hand at 45 games, 60%).
set -euo pipefail
cd ~/fow/repo
source ~/fow/runs/logs/c25env.sh
OPP="--opponent-net $HOME/fow/runs/opp-a/opp.bin"
V9="$V8BF $OPP"
fast c13-b2 190000 200 "$V9 --option blind=2.5" "$V9" &
wait
