#!/bin/zsh
# beam searches, one colour after the other (three workers each)
cd ~/fow-sprint/repo
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:$HOME/fow-sprint/runs/analysis/openings-2026-11-22
OUT=$HOME/fow-sprint/runs/analysis/crossing-2026-11-23
~/fow-sprint/.venv/bin/python -u $OUT/design2.py white ${1:-10} 12 > $OUT/design-white.log 2>&1
~/fow-sprint/.venv/bin/python -u $OUT/design2.py black ${1:-10} 12 > $OUT/design-black.log 2>&1
