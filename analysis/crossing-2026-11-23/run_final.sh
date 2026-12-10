#!/bin/zsh
# everything after the beam searches: pick the books, cross them (per game and pooled), other teams' books, pooled baseline, tables
cd ~/fow-sprint/repo
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:$HOME/fow-sprint/runs/analysis/openings-2026-11-22
OUT=$HOME/fow-sprint/runs/analysis/crossing-2026-11-23
PY=$HOME/fow-sprint/.venv/bin/python
$PY -u $OUT/finalize.py
$PY -u $OUT/runbooks.py file $OUT/designed-books.json test designed
$PY -u $OUT/runbooks.py file $OUT/designed-books.json design designed
$PY -u $OUT/evalbooks.py file $OUT/designed-books.json test designed 100
$PY -u $OUT/evalbooks.py file $OUT/designed-books.json design designed
$PY -u $OUT/runbooks.py teams
$PY -u $OUT/evalbooks.py file $OUT/teams-books.json test teams
$PY -u $OUT/evalbooks.py baseline 120
$PY -u $OUT/rawscan2.py > $OUT/rawscan2.txt
$PY -u $OUT/analyse.py > $OUT/analyse.log
$PY -u $OUT/analyse_pooled.py > $OUT/analyse_pooled.log
echo FINAL-DONE
