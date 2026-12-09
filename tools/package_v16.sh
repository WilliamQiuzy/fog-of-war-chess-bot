#!/usr/bin/env bash
# Builds the bot that played on the ladder as version 16 from this tree and the files in models/v16.
#   tools/package_v16.sh [OUT.zip] [extra arguments for sprint.box.package_bot, e.g. --check]
# Needs: starter/ and third_party/stockfish-16/ (python tools/fetch_deps.py all) and the packages in requirements.txt.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
OUT="${1:-dist/preface-v16.zip}"
shift || true
MODELS=models/v16
ENGINE=third_party/stockfish-16
exec "${PYTHON:-python3}" -m sprint.box.package_bot --kind hybrid --out "$OUT" \
    --checkpoint "$MODELS/model.pt" --eval-weights "$MODELS/eval.json" --opponent-net "$MODELS/opp.bin" \
    --prepared "$MODELS/prepared.json" \
    --engine-source "$ENGINE/sf_16.tar.gz" --engine-net "$ENGINE/nn-5af11540bbfe.nnue" \
    --variety 6 --repertoire triangle --guide weight_strength=0.0 \
    --option aversion=3.0 --option belief_particles=40000 --option deepen_fraction=0.15 \
    --option engine_aversion=3.0 --option engine_nodes=5000 --option engine_share=0.15 --option engine_veto=0.03 \
    --option late_reduction=1 --option loss_tolerance=0 --option null_reduction=2 --option partial_second=1 \
    --option prior_bonus=0.15 --option prior_check_weight=0.4 --option prior_eval_strength=0.75 \
    --option prior_floor=0.05 --option prior_threads=4 --option risk_rule=2 --option risk_strength=1 \
    --option time_base=1.2 --option time_cap=12 --option time_share=0.05 --option tt_megabytes=64 \
    --option unaware=0.3 "$@"
