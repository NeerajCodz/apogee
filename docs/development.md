# Development

## Python setup

Use Python 3.12 and uv 0.13.13. From the repository root, install all development,
simulation and training extras using the committed lockfile:

```sh
uv sync --locked --extra sim --extra train --extra dev
uv run --locked python -c "import apogee, gymnasium, mujoco, torch, stable_baselines3; print('imports OK')"
```

`--locked` fails if `pyproject.toml` and `uv.lock` are out of sync; it does not
update the lockfile. After intentionally changing dependencies, run `uv lock`,
review and commit the resulting `uv.lock`. Install only selected extras for a
smaller environment, e.g. `uv sync --locked --extra sim --extra dev` for the
simulation and development tools. Training checks require the `train` extra.

On Linux and Windows the lock uses the official CPU-only PyTorch index; macOS
uses native PyPI wheels. `CUDA_VISIBLE_DEVICES=''` disables CUDA device
visibility in the CPU workflow. Installing the CPU wheel does not provide GPU
training; a separate, explicitly configured GPU environment is future work.
The project has not yet been validated on every OS or architecture.

## Verification

```sh
uv run --locked ruff format --check .
uv run --locked ruff check .
env -u DISPLAY CUDA_VISIBLE_DEVICES='' uv run --locked pytest -q
```

The Linux CI job runs these checks, including a tiny MuJoCo free-fall model and
imports. This checks headless physics installation, not rocket fidelity, an RL
environment, or rendered images. Rendering is optional: for OSMesa on Linux,
install the appropriate system libraries (including `libosmesa6`) and configure
`MUJOCO_GL=osmesa` before importing MuJoCo. Some OpenGL integrations also need
`PYOPENGL_PLATFORM=osmesa`. Rendering is not tested by this workflow.

The future viewer will use Node 22 and pnpm when it is initialized. These files
do not configure a Codex cloud environment; configure that separately in Codex
settings. Cloud setup and platform-specific rendering remain to be verified on
their actual hosts.
