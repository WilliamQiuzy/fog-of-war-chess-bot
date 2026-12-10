#!/bin/zsh
# Final pass for the Knight Vision clone: select by validation, then every held-out number.
# Run from anywhere; one process at a time (they share the MPS device).
set -e
S=~/fow-sprint/runs/analysis/clone-2026-11-23
R=~/fow-sprint/runs/kv-clone
PY=~/fow-sprint/.venv/bin/python
cd ~/fow-sprint/repo
export CLONE_TEAM=kv PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:$S
$PY $S/finalize.py select > $R/logs/select.log 2>&1
NETS=(--net clone=$R/ckpt-best.pt)
for run in $R/*/metrics.jsonl; do name=${run:h:t}; NETS+=(--net $name=$R/$name/ckpt-best.pt); done
$PY $S/evaluate.py $NETS --sets kv-test ../gg-clone/gg-test --out $R/eval-test.json > $R/logs/eval-test.log 2>&1
$PY $S/evaluate.py --net clone=$R/ckpt-best.pt --sets kv-val --out $R/eval-val.json > $R/logs/eval-val.log 2>&1
$PY $S/ceiling.py --net clone=$R/ckpt-best.pt --min-version 36 --out $R/ceiling.json > $R/logs/ceiling.log 2>&1
$PY $S/determinism.py --net clone=$R/ckpt-best.pt --focus-version 36 --test-ranks $R/eval-test-ranks.npz --out $R/determinism.json > $R/logs/determinism.log 2>&1
$PY $S/live_check.py --checkpoint $R/ckpt-best.pt --games 30 2> $R/logs/live-check.log | tail -1 > $R/live-check.json
$PY $S/base_insample.py train val test > $R/logs/base-insample.log 2>&1
$PY $S/finalize.py merge >> $R/logs/select.log 2>&1
echo done > $R/logs/final.done
