# Codex cloud setup

Create an **APOGEE** environment for `NeerajCodz/apogee` using the Universal
Linux image, Python 3.12 (including `venv`), and Node.js 22 with Corepack.
The setup user needs a writable Corepack shim directory and either
`libosmesa6` preinstalled, root, or non-interactive sudo for apt.

Set the following in the environment settings so they persist in task shells.
The setup script also sets them before its first Python process.

```text
MUJOCO_GL=osmesa
PYOPENGL_PLATFORM=osmesa
PYTHONUNBUFFERED=1
CUDA_VISIBLE_DEVICES=
```

Allow package downloads during setup and run `bash scripts/codex-setup.sh`.
Task execution can stay offline. The script uses uv 0.13.13, bootstrapping
it in `~/.local/share/apogee/uv-0.13.13` if necessary. It syncs the sim,
train and dev extras to `.venv`. A missing or stale `uv.lock` fails setup.
Restore the committed lock or update it deliberately as described in
[Development](development.md). Corepack prepares pnpm 10.28.2. A root
`pnpm-lock.yaml` triggers a frozen install. Keep any future `packageManager`
field aligned with this pin.

## Verification

The script runs the CPU import and free-fall tests with `DISPLAY` unset.
Select `device="cpu"` in training code. Rendering is optional. To check an
actual offscreen RGB frame separately, run these commands from the root
with the settings above. They use the installed environment directly.

```bash
.venv/bin/python -m pytest -q
env -u DISPLAY .venv/bin/python - <<'PY'
import mujoco

model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom type="sphere" size=".1"/></worldbody></mujoco>')
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
with mujoco.Renderer(model, height=64, width=64) as renderer:
    renderer.update_scene(data)
    frame = renderer.render()
    assert frame.shape == (64, 64, 3) and frame.dtype.name == "uint8"
    print("OSMesa RGB frame OK")
PY
```

Record the Universal image revision, commit, OS, CPU, setup log, package
versions (`.venv/bin/python -m pip` may be absent, so use `uv pip list`),
test outcomes and any skipped checks. Use
`~/.local/share/apogee/uv-0.13.13/bin/uv` if setup bootstrapped uv.
Cloud setup and offscreen rendering remain unverified until executed on the
target host. Report those checks separately from CPU physics and training.
