# Development

## Python setup

Use Python 3.12 and uv 0.13.13. Run the Linux commands below from the
repository root. The locked simulation, training and development extras
cover the full Python suite.

```sh
uv sync --locked --extra sim --extra train --extra dev
uv pip check
```

A stale lock fails the sync. After an intentional dependency change, run
`uv lock`, review the diff and commit [the lockfile](../uv.lock). For
simulation work alone, use `uv sync --locked --extra sim --extra dev`
and the focused checks below. The full suite also imports training packages.

The lock selects CPU-only PyTorch wheels for Linux and Windows and native
PyPI wheels for macOS. The trainer selects CPU explicitly. A passing Linux
run covers that software and hardware combination only.

## Verification

Start with the [four reproducible outcomes](task-contract.md#reproduce-four-outcomes).
Then run the focused headless tests. They require neither a display nor a
renderer.

```sh
env -u DISPLAY CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest -q -W error \
    tests/test_frame_contract.py tests/simulation/test_rocket_model.py \
    tests/simulation/test_physics_contract.py tests/envs
```

| Check | What a failure can reveal |
| --- | --- |
| [Scene and contacts](../tests/simulation/test_rocket_model.py) | Incorrect mass or inertia, actuator names, initial overlap or contact geometry |
| [Physics at 5 and 10 ms](../tests/simulation/test_physics_contract.py) | Incorrect free fall, hover or signed angular impulse. The assertions account for the integration error at each timestep. |
| [Registered environment](../tests/envs/test_contract.py) | Gymnasium API violations, shared state, replay drift, control mapping or outcome precedence errors |
| [Configured resets](../tests/envs/test_configured.py) | Invalid ranges, precision loss at inclusive thresholds, stale contact history or incorrect elapsed time |
| [Episode lifecycle](../tests/envs/test_lifecycle.py) | Invalid inputs advancing time, nonfinite rewards or repeated terminal events |

The [source XML](../assets/mujoco/rocket_landing.xml) and
[packaged XML](../src/apogee/assets/rocket_landing.xml) must stay identical.
The [model packaging test](../tests/envs/test_rocket.py) compares their bytes.
The replay checks use absolute and relative tolerances of 1e−6 for float32
observations on the same stack. Keep the software versions, seeds, start
options and action sequence fixed when investigating differences.

For the full [CPU workflow](../.github/workflows/ci.yml), install all three
extras and run the following checks. Use `-rs` to show skipped tests.

```sh
.venv/bin/ruff format --check .
.venv/bin/ruff check .
env -u DISPLAY CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest -q -rs
```

Short training tests cover the [run and checkpoint lifecycle](../tests/training/test_train.py).
Use the [benchmark instructions](../src/apogee/evaluation/benchmark.md) to
evaluate trusted local runs on identical starts. A successful save and reload
alone gives no evidence of landing quality.

## Optional graphics and replay

The default suite exercises recording logic and error paths. To test actual
Linux RGB rendering and video, install `libosmesa6`, FFmpeg with `libx264`
and `-fps_mode` support, and ffprobe. Start a fresh process so the backend
can be selected before importing MuJoCo or OpenGL.

```sh
env -u DISPLAY APOGEE_TEST_OSMESA=1 .venv/bin/python -m pytest -q \
    tests/simulation/test_offscreen.py tests/simulation/test_capture.py
```

See [rollout capture](../src/apogee/simulation/capture.md) for video and
telemetry-only examples. The [Three.js replay viewer](../apps/viewer/README.md)
has its own Node.js 22 and pnpm 10.28.2 setup, tests and build. The Python
suite can run independently of the viewer.

## Cloud setup and release evidence

For the Universal image, follow the [cloud setup guide](codex-cloud.md).
Configure the persistent CPU and headless settings, then run
`bash scripts/codex-setup.sh` during the network-enabled setup phase.
Check the installed environment offline.

```sh
uv lock --check --offline
uv pip check --offline
env -u DISPLAY CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest -q tests/test_tooling_smoke.py
```

Record the revision and [CPU checks run](https://github.com/NeerajCodz/apogee/actions)
in the [release checklist](release-checklist.md). Report skipped checks,
OSMesa, viewer and target cloud image verification separately.
