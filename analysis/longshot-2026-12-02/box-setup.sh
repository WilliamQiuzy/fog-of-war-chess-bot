#!/bin/bash
# Run on the box at the start of a session of the long-shot phase: the Python environment the
# mirror uses and a look at the machine.
set -uo pipefail
ROOT="$HOME/fow-sprint"
mkdir -p "$ROOT/runs/logs" "$ROOT/runs/arena-spar"
ln -sfn "$HOME/fow/.venv" "$ROOT/.venv"
"$ROOT/.venv/bin/python" -c "import torch, chess, numpy; print('torch', torch.__version__, 'chess', chess.__version__)"
echo "cores $(nproc); load $(cut -d' ' -f1-3 /proc/loadavg); $(df -h "$HOME" | tail -n 1)"
ls "$ROOT/runs/arena-spar" 2>/dev/null | tr '\n' ' '; echo
