#!/usr/bin/env bash
# Run during environment setup, when network access is available.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [[ "$(uname -s)" != Linux ]]; then
  echo 'This setup script requires a Debian-compatible Linux environment.' >&2
  exit 1
fi
if (( EUID == 0 )); then
  SUDO=()
else
  SUDO=(sudo)
fi
"${SUDO[@]}" apt-get update
"${SUDO[@]}" apt-get install -y libgl1 libegl1 libosmesa6 libglfw3 ffmpeg build-essential

python3 -m pip install --upgrade pip 'uv==0.13.13'
python3 -m uv venv --python 3.12
if [[ -f uv.lock ]]; then
  python3 -m uv sync --locked --extra sim --extra train --extra dev
else
  python3 -m uv pip install --python .venv/bin/python -e '.[sim,train,dev]'
fi

if ! command -v corepack >/dev/null 2>&1; then
  echo 'Corepack is required; enable it for the configured Node.js 22 installation.' >&2
  exit 1
fi
corepack enable
corepack prepare pnpm@10.28.2 --activate
pnpm --version

if [[ -f pnpm-lock.yaml ]]; then
  pnpm install --frozen-lockfile
fi

.venv/bin/python -c 'import apogee, gymnasium, mujoco, torch; print("APOGEE imports OK; PyTorch", torch.__version__)'
