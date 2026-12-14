# APOGEE

APOGEE is a CPU-first research environment for **3D landing in simulation**.
MuJoCo advances the scene. Gymnasium exposes the task to a controller or a
learned policy. A separate evaluator measures what happened, and a Three.js
viewer replays the recording.

[Quickstart](#run-a-headless-comparison) · [Task contract](docs/task-contract.md) ·
[Architecture](docs/architecture.md) · [Reward study](src/apogee/training/ablation-results.md)

[![Flight replay showing the simulated PID controller at the start of a 3.5-second descent](docs/simulation-replay.png)](apps/viewer/README.md)

*The bundled replay shows one fixed debug start. The controller and learned
policies are evaluated separately on a panel of 36 held-out starts.*

## Run a headless comparison

From the repository root on Linux, use Python 3.12 and uv 0.13.13.
No display, GPU or Node installation is needed for these commands.

```sh
uv sync --locked --extra sim --extra train --extra dev
. .venv/bin/activate
python -m apogee.evaluation.benchmark --policy controller --output controller.json
python -m apogee.evaluation.benchmark --policy random --output random.json
python - <<'PY'
import json
from pathlib import Path

for policy in ("controller", "random"):
    report = json.loads(Path(f"{policy}.json").read_text())
    print(policy, report["summary"]["counts"])
PY
```

Choose fresh filenames for each run. Each report includes the exact reset
seeds, policy, episode outcomes, first-contact measurements and terminal position,
speed, tilt and spin.
Only `landed` counts as success. See the [scenario grid](src/apogee/evaluation/suite.md)
and [report format](src/apogee/evaluation/benchmark.md).

## Results on the fixed grid

| Policy | Landed | Crashed | Out of bounds | Timed out |
| --- | ---: | ---: | ---: | ---: |
| [Uniform random](src/apogee/evaluation/benchmark.md) | 0 | 36 | 0 | 0 |
| [PID descent](src/apogee/evaluation/pid.md) | 20 | 16 | 0 | 0 |
| [PPO, 100,000 interactions, seed 42](src/apogee/training/offpolicy.md#longer-ppo-check) | 0 | 0 | 33 | 3 |

These observations use the default task settings on one Linux CPU stack.
A single training seed cannot establish how well an algorithm generalizes.

In a [separate reward study](src/apogee/training/ablation-results.md),
four PPO reward settings each ran with eight training seeds, a 20-second
limit and different world bounds. **No landings occurred in 4,608 evaluation
episodes.** The report breaks down how each reward affected failure modes
and includes commands to recompute the tables from the recorded outcomes.

## Train and evaluate a checkpoint

With the Python environment above activated, run a short integration check.

```sh
run=$(python -m apogee.training.train --algorithm ppo --seed 42 --steps 64 --eval-every 32)
python -m apogee.evaluation.benchmark --policy checkpoint --run-dir "$run" --output "$run/report.json"
```

Each invocation of the [trainer](src/apogee/training/README.md) allocates a
new directory. Keep its configuration, manifest, metrics and checkpoint
together. Load only trusted local checkpoints. For a controlled comparison
of PPO, SAC and TD3, follow the [CPU comparison guide](src/apogee/training/offpolicy.md).

## Replay an episode

Use Node 22 and pnpm 10.28.2 for the viewer. Start the local server from the
repository root.

```sh
pnpm --dir apps/viewer install --frozen-lockfile
pnpm --dir apps/viewer test
pnpm --dir apps/viewer build
python3 -m http.server 8080 --bind 127.0.0.1 --directory apps/viewer/dist
```

Open [the viewer](http://127.0.0.1:8080/) and press **Play**. To inspect
another run, [record an episode](src/apogee/simulation/capture.md) and select
its `trajectory.json` with **Open JSON**. Video encoding is optional. The
[viewer](apps/viewer/README.md) interpolates poses for display only.

## Contribute

- Start with the [development checks](docs/development.md) or the
  [Linux cloud setup](docs/codex-cloud.md).
- Follow the [environment interface](src/apogee/envs/README.md),
  [reward definitions](src/apogee/rewards/README.md), [configuration](docs/configuration.md)
  and [telemetry contract](docs/telemetry/v1.md).
- Run [CI checks](.github/workflows/ci.yml) before opening a PR. Link the
  issue, describe the behavior change and include test results and any skips.
  Use the [release checklist](docs/release-checklist.md) for benchmark claims.

This is a simplified numerical task with idealized controls. It provides
no evidence of real-world flight performance.
