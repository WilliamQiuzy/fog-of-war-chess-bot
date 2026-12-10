#!/usr/bin/env bash
# Runs on the box.  Where does depth stop paying?  The candidate against itself with the depth capped:
# md4 now, md3 once the prior-bonus match is over (both 90+1).
set -euo pipefail
cd ~/fow/repo
source ~/fow/runs/logs/c4env.sh
fast md4-vs-c4-fast 54000 200 "$C4 --option max_depth=4" "$C4"
wait_for prior03-vs-c4-fast
fast md3-vs-c4-fast 51000 200 "$C4 --option max_depth=3" "$C4"
