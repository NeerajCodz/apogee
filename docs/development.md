# Development

## Initial setup

Use Python 3.12 and uv. From the repository root:

```sh
uv venv --python 3.12
uv pip install --python .venv/bin/python -e '.[sim,train,dev]'
.venv/bin/python -c "import apogee, gymnasium, mujoco; print('imports OK')"
```

The setup is a starting point, not a locked or verified environment. Add a lockfile and CI as the tooling ticket is implemented. CPU is the default target; training device selection should be explicit in the future training CLI.

For headless Linux rendering, install appropriate system libraries, including `libosmesa6`, and set `MUJOCO_GL=osmesa` before importing MuJoCo. Depending on the chosen renderer, `PYOPENGL_PLATFORM=osmesa` may also be required. Rendering needs an actual smoke test on the target host. The future viewer will use Node 22 and pnpm when it is initialized.

This repository alone cannot configure a Codex cloud environment. Set up the cloud environment separately in Codex settings; do not assume these files change cloud settings.
