#!/usr/bin/env bash
# Run during setup, while package registries are reachable.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

fail() { echo "APOGEE setup: $*" >&2; exit 1; }
[[ "$(uname -s)" == Linux ]] || fail "Use a Debian-compatible Linux image."
[[ -s uv.lock ]] || fail "Restore the committed uv.lock before setup."
[[ "$(node --version)" == v22.* ]] || fail "Select Node.js 22."
command -v corepack >/dev/null || fail "Node.js 22 with Corepack is required."

unset DISPLAY
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=""
python3.12 --version
node --version

if [[ "$(dpkg-query -W -f='${Status}' libosmesa6 2>/dev/null)" != 'install ok installed' ]]; then
  sudo_cmd=()
  if (( EUID != 0 )); then
    command -v sudo >/dev/null || fail "Preinstall libosmesa6 or provide sudo."
    sudo_cmd=(sudo -n)
  fi
  "${sudo_cmd[@]}" apt-get update
  "${sudo_cmd[@]}" apt-get install -y --no-install-recommends libosmesa6
fi
dpkg-query -W libosmesa6

# Keep bootstrap tools outside the project environment managed by uv.
uv_version=0.13.13
if [[ "$(uv --version 2>/dev/null) " != "uv $uv_version "* ]]; then
  tools="$HOME/.local/share/apogee/uv-$uv_version"
  python3.12 -m venv "$tools"
  "$tools/bin/python" -m pip install "uv==$uv_version"
  export PATH="$tools/bin:$PATH"
fi
uv --version
uv sync --locked --python python3.12 --extra sim --extra train --extra dev

corepack enable pnpm
corepack prepare pnpm@10.28.2 --activate
[[ "$(pnpm --version)" == 10.28.2 ]] || fail "Expected pnpm 10.28.2."
pnpm --version
if [[ -f pnpm-lock.yaml ]]; then
  pnpm install --frozen-lockfile
fi

.venv/bin/python -m pytest -q tests/test_tooling_smoke.py
