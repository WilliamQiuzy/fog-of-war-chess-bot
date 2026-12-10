#!/bin/bash
# Run on the box at the start of a session of the evaluation-net phase: the Python environment the
# mirror uses, Stockfish as the labelling tool (never shipped, never run in a game), and a look at the data.
set -uo pipefail
ROOT="$HOME/fow-sprint"
mkdir -p "$ROOT/runs/logs"
ln -sfn "$HOME/fow/.venv" "$ROOT/.venv"
if ! command -v stockfish > /dev/null && [ ! -x /usr/games/stockfish ]; then
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q stockfish > "$ROOT/runs/logs/apt-stockfish.log" 2>&1 \
    || { sudo apt-get update -q >> "$ROOT/runs/logs/apt-stockfish.log" 2>&1; sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q stockfish >> "$ROOT/runs/logs/apt-stockfish.log" 2>&1; }
fi
SF="$(command -v stockfish || echo /usr/games/stockfish)"
echo "stockfish: $SF"
printf 'uci\nposition startpos\neval\ngo depth 6\n' | (cat; sleep 2; echo quit) | "$SF" 2>&1 | grep -E "^id name|Final evaluation|^bestmove|NNUE" | head -n 6
for d in positions-sp62 positions-sp positions-f62; do
  echo "$d: $(ls "$HOME/fow/data/$d" 2>/dev/null | grep -c 'pos-.*npz') shards, $(du -sh "$HOME/fow/data/$d" 2>/dev/null | cut -f1); json: $(ls "$HOME/fow/data/$d" 2>/dev/null | grep json | tr '\n' ' ')"
done
"$ROOT/.venv/bin/python" -c "import torch, chess, numpy; print('torch', torch.__version__, 'gpus', torch.cuda.device_count(), 'chess', chess.__version__)"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader
df -h "$HOME" | tail -n 1
