#!/bin/zsh
OUT=$HOME/fow-sprint/runs/analysis/crossing-2026-11-23
until grep -q "^depth 12" $OUT/design-black.log 2>/dev/null && ! pgrep -f "crossing-2026-11-23/design2.py" > /dev/null; do sleep 5; done
$OUT/run_final.sh > $OUT/final.log 2>&1
