#!/usr/bin/env bash
# One-time setup of the rented training box (Ubuntu 24.04 + NVIDIA drivers). Safe to re-run.
#   ssh user@box 'bash -s' < sprint/box/bootstrap.sh
set -euo pipefail

ROOT="${FOW_ROOT:-$HOME/fow}"
mkdir -p "$ROOT"/repo "$ROOT"/data/replays "$ROOT"/data/dataset "$ROOT"/runs

sudo apt-get update -qq
# g++-12 is the arena's compiler: the submission must be built with it here before it is uploaded.
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-venv python3-dev build-essential g++-12 rsync tmux htop

if [ ! -x "$ROOT/.venv/bin/python" ]; then
  python3 -m venv "$ROOT/.venv"
fi
"$ROOT/.venv/bin/pip" install -q --upgrade pip
"$ROOT/.venv/bin/pip" install -q torch --index-url https://download.pytorch.org/whl/cu128
"$ROOT/.venv/bin/pip" install -q 'chess==1.11.2' numpy pytest onnx onnxruntime

echo "--- machine ---"
nproc
free -g | sed -n '2p'
df -h "$ROOT" | tail -1
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
"$ROOT/.venv/bin/python" - <<'PY'
import chess, numpy, torch
print("python ok: torch", torch.__version__, "cuda", torch.cuda.is_available(),
      "gpus", torch.cuda.device_count(), "numpy", numpy.__version__, "chess", chess.__version__)
PY
echo "--- cgroup v2 controllers (needed for the constrained arena) ---"
cat /sys/fs/cgroup/cgroup.controllers
