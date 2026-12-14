# Codex cloud setup

For `NeerajCodz/apogee`, use the Universal Linux image with Python 3.12
and `venv`. The setup script targets Debian-compatible Linux. Preinstall
`libosmesa6` or allow the setup user to install it with apt as root or via
non-interactive sudo. The [viewer](../apps/viewer/README.md) also needs
Node.js 22 with Corepack and a writable shim directory.

## Prepare dependencies

Choose one setup command from the repository root while package registries
are reachable.

| Scope | Command |
| --- | --- |
| Python and any checked-in frontend | `bash scripts/codex-setup.sh` |
| Python without Node, Corepack or pnpm | `bash scripts/codex-setup.sh --no-frontend` |

Both modes provision OSMesa, select uv 0.13.13 and install the locked
simulation, training and development extras into `.venv`. The script can
bootstrap uv under `~/.local/share/apogee/uv-0.13.13`. Missing or stale
`uv.lock` fails setup. For CPU-only checks without installing system
libraries, use the [development commands](development.md) directly.

The default mode prepares pnpm 10.28.2 if `apps/viewer/package.json` or
a root `pnpm-lock.yaml` exists. The viewer needs its own matching
`apps/viewer/pnpm-lock.yaml`. The script runs
`pnpm --dir apps/viewer install --frozen-lockfile` when the viewer package
is present. A root lockfile also triggers a separate frozen install at
the root. A failed install stops setup. Restore the matching committed
lockfile before retrying. Without either frontend entry point the script
skips Node entirely.

## Runtime and checks

The setup script runs the CPU import and free-fall checks with `DISPLAY`
unset. Its exports last only for the setup process. Set the following
variables in the cloud environment for persistent offscreen rendering and
CPU training. Select `device="cpu"` in the training configuration.

```text
MUJOCO_GL=osmesa
PYOPENGL_PLATFORM=osmesa
PYTHONUNBUFFERED=1
CUDA_VISIBLE_DEVICES=
```

After setup these checks can run offline from the repository root.
Run the viewer commands only when that package was installed.

```sh
env -u DISPLAY .venv/bin/python -m pytest -q
pnpm --dir apps/viewer test
pnpm --dir apps/viewer build
```

To exercise real RGB frames, run the following optional check. For video,
install FFmpeg and ffprobe separately and follow [capture verification](../src/apogee/simulation/capture.md).

```sh
env -u DISPLAY APOGEE_TEST_OSMESA=1 .venv/bin/python -m pytest -q tests/simulation/test_offscreen.py
```

Record the image revision, commit, CPU, OS, setup log, package versions,
test results and skipped checks with each run. Inspect the environment
with `uv pip list --python .venv/bin/python`. Report hosted verification
separately from local Linux results.
