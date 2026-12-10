#!/bin/bash
# Run on the box inside tmux: one fit of the truth head.  box-fit.sh NAME GPU DATA STEPS [train.py arguments ...]
# Starts from the live network; output ~/fow-sprint/runs/truth-NAME, log runs/logs/fit-NAME.log ending in exit=N.
set -uo pipefail
NAME="${1:?usage: box-fit.sh NAME GPU DATA STEPS [args]}"; GPU="${2:?}"; DATA="${3:?}"; STEPS="${4:?}"; shift 4
R="$HOME/fow-sprint"; L="$R/runs/logs"
cd "$R/repo" || exit 1
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 PATH="$R/.venv/bin:$PATH" CUDA_VISIBLE_DEVICES="$GPU"
python -m sprint.train.train --data "$R/data/$DATA" --out "$R/runs/truth-$NAME" --init "$R/runs/box-v3-risk-128x10/ckpt-best.pt" \
    --leaderboard "$(ls "$R"/data/leaderboard-*.json | tail -n 1)" --steps "$STEPS" --eval-every 500 --warmup 200 "$@" > "$L/fit-$NAME.log" 2>&1
echo "exit=$?" >> "$L/fit-$NAME.log"
python - "$R/runs/truth-$NAME/metrics.jsonl" >> "$L/fit-$NAME.log" <<'PY'
import json, sys
rows = [json.loads(line) for line in open(sys.argv[1])]
val = [row for row in rows if row["split"] == "val"]
keys = ("step", "loss_truth", "truth_error", "truth_regret", "truth_played_regret", "truth_best", "loss_policy", "policy_top1", "risk_safe_pick")
for row in val[:: max(1, len(val) // 8)] + val[-1:]:
    print("val", {key: round(row[key], 4) for key in keys if key in row})
best = min(val, key=lambda row: row.get("loss_truth", 9.0))
print("best", {key: round(best[key], 4) for key in keys if key in best})
PY
