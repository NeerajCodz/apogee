# APOGEE

APOGEE is a CPU-first reinforcement learning project for **3D powered rocket
landing**. You can step a MuJoCo scene, calculate individual reward terms and
validate recorded trajectories. The Gymnasium environment, training and
evaluation pipelines, and Three.js viewer are still in development. There is
no measured PPO baseline yet.

## Run your first physics check

Use Python **3.12** and uv **0.13.13**. From the repository root on Linux,
install the locked dependencies and run the model tests without a display or GPU.

```sh
uv sync --locked --extra sim --extra train --extra dev
env -u DISPLAY CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest -q tests/simulation/test_rocket_model.py
```

The tests load [the scene](assets/mujoco/rocket_landing.xml), compare free fall
with ideal hover and check which surfaces make contact. They run without a
renderer. The full suite also imports PyTorch and Stable-Baselines3, which is
why the command installs the `train` extra.

## Where to make a change

| Area | Interface | Focused tests |
| --- | --- | --- |
| [MuJoCo model](assets/mujoco/README.md) | Rigid bodies, pad and contacts in SI units. The model takes physical actuator commands. | [Physics](tests/simulation/test_rocket_model.py) |
| [Reward shaping](src/apogee/rewards/README.md) | `compute_reward` takes one transition and returns raw terms, weighted terms and their sum. The caller supplies the outcome. | [Rewards](tests/rewards/test_shaping.py) |
| [Telemetry v1](docs/telemetry/v1.md) | `parse_recording` validates decoded data. The [sample recording](tests/fixtures/telemetry/landing-v1.json) is synthetic. | [Telemetry](tests/test_telemetry_v1.py) |

Read the [architecture](docs/architecture.md) and [v1 task contract](docs/task-contract.md)
before changing shared interfaces. World +Z points up. Quaternions use
`(w, x, y, z)` and rotate from body to world. The proposed Gymnasium layer
maps normalized actions to physical controls, advances physics and classifies
each episode. Keep viewer coordinate conversion at the telemetry boundary.

## Before opening a pull request

Run the [CPU checks](.github/workflows/ci.yml) from the same checkout.

```sh
.venv/bin/ruff format --check .
.venv/bin/ruff check .
env -u DISPLAY CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest -q
```

Link the issue and report the exact commands, results and skipped checks.
For experiment comparisons, save the revision, resolved settings, seeds and
hardware. Evaluate on held-out scenarios and report landing outcomes separately
from training return.

See [development](docs/development.md) for lockfile changes and optional
OSMesa rendering, or [cloud setup](docs/codex-cloud.md) for the Linux setup
script. Node.js 22 and pnpm 10.28.2 are reserved for the [viewer](apps/viewer/).
The Python checks need neither tool.
