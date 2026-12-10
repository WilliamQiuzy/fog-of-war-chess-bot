#!/bin/bash
# The box copy of run_kv_final.sh: select by validation, then every held-out number (cuda).
set -e
S=$HOME/fow-sprint/runs/analysis/clone-2026-11-23
R=$HOME/fow-sprint/runs/kv-clone
PY=$HOME/fow-sprint/.venv/bin/python
cd $HOME/fow-sprint/repo
export CLONE_TEAM=kv PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:$S CUDA_VISIBLE_DEVICES=0
$PY $S/finalize.py select > $R/logs/select.log 2>&1
NETS=(--net clone=$R/ckpt-best.pt)
for run in $R/*/metrics.jsonl; do name=$(basename $(dirname $run)); NETS+=(--net $name=$R/$name/ckpt-best.pt); done
$PY $S/evaluate.py "${NETS[@]}" --sets kv-test ../gg-clone/gg-test --out $R/eval-test.json > $R/logs/eval-test.log 2>&1
$PY $S/evaluate.py --net clone=$R/ckpt-best.pt --sets kv-val --out $R/eval-val.json > $R/logs/eval-val.log 2>&1
$PY $S/ceiling.py --net clone=$R/ckpt-best.pt --min-version 36 --out $R/ceiling.json > $R/logs/ceiling.log 2>&1
$PY $S/determinism.py --net clone=$R/ckpt-best.pt --focus-version 36 --test-ranks $R/eval-test-ranks.npz --out $R/determinism.json > $R/logs/determinism.log 2>&1
$PY $S/base_insample.py train val test > $R/logs/base-insample.log 2>&1
$PY $S/finalize.py merge >> $R/logs/select.log 2>&1
echo done > $R/logs/final.done
