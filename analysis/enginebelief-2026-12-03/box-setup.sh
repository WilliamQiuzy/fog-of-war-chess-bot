#!/bin/bash
# Run on the box at the start of a session of the engine-on-belief phase: the Python environment
# the mirror uses, Stockfish (the engine under test and the judge), the libraries, a look round.
set -uo pipefail
ROOT="$HOME/fow-sprint"; LOGS="$ROOT/runs/logs"
mkdir -p "$LOGS"
ln -sfn "$HOME/fow/.venv" "$ROOT/.venv"
if ! command -v stockfish > /dev/null && [ ! -x /usr/games/stockfish ]; then
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q stockfish > "$LOGS/apt-stockfish.log" 2>&1 \
    || { sudo apt-get update -q >> "$LOGS/apt-stockfish.log" 2>&1; sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q stockfish >> "$LOGS/apt-stockfish.log" 2>&1; }
fi
SF="$(command -v stockfish || echo /usr/games/stockfish)"
echo "stockfish: $SF"
printf 'uci\nposition startpos\ngo depth 8\n' | (cat; sleep 1; echo quit) | "$SF" 2>&1 | grep -E "^id name|^bestmove" | head -n 2
export PATH="$ROOT/.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
cd "$ROOT" || exit 1
{ (cd repo/sprint/engine && ./build.sh) && (cd repo/sprint/search && ./build.sh); } > "$LOGS/engine-build.log" 2>&1
echo "libraries exit=$? ($(grep -c '^built' "$LOGS/engine-build.log") built; warnings: $(grep -c 'warning' "$LOGS/engine-build.log"))"
python -c "import torch, chess, chess.engine; print('torch', torch.__version__, 'chess', chess.__version__)"
echo "ladder games: $(ls "$ROOT/data/ladder/games" | wc -l); leaderboards: $(ls "$ROOT/data" | grep -c leaderboard); cores $(nproc); load $(cut -d' ' -f1-3 /proc/loadavg)"
