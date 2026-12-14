# CPU policy training

From a checkout, use Python 3.12 and the locked simulation, training and dev extras.
No renderer, display or GPU is required. The CLI prints a new run directory on
success. These short commands check the pipeline without measuring policy quality.

```sh
uv sync --locked --extra sim --extra train --extra dev
.venv/bin/python -m apogee.training.train --config configs/default.json \
    --algorithm ppo --steps 64 --seed 42 --eval-every 32 \
    --output runs --log-dir runs/logs --tensorboard
.venv/bin/python -m pytest -q tests/training
```

## Contract

Training uses one registered `Apogee/RocketLanding-v0`, one Torch CPU thread
and unnormalized float32 observations and rewards. The [v1 configuration](../../../docs/configuration.md)
controls simulation timing, task thresholds, reward weights, algorithm, seed,
device and interactions. The CLI overrides the three training fields
`--algorithm`, `--seed` and `--steps` after validating the base file.
Omit `--config` for the built-in defaults. The simulator has no propellant
model, so keep the fuel weight zero. Training uses the environment's
[train distribution](../envs/README.md). Seeds 9000–9035 and 9040 are reserved.
Use independent processes for concurrent runs because SB3 seeds global RNGs.

PPO uses MlpPolicy with 64×64 tanh actor and critic networks, learning rate
0.0003, discount 0.99, GAE λ 0.95, clip range 0.2 and ten optimization epochs.
To hit the exact step budget, the rollout length is its largest divisor from
2 through 1024. If none exists the command fails before training. Batch size
is the largest divisor of that length from 2 through 64, or the full rollout
if needed. Other settings use locked SB3 defaults. Changing the budget can
change these sizes, so compare like budgets.

A positive `--eval-every N` runs a single deterministic monitoring episode
every N interactions and at the end. It uses a separate environment, the
evaluation distribution and seed 9040, with no checkpoint selection. During
a PPO rollout the last updated policy is reused. See `updated_through` for
its actual update step. At rollout boundaries validation follows optimization.
Zero (default) disables monitoring. Use the separate fixed-grid benchmark for
comparisons across training seeds. Success always means the outcome `landed`.

## Files and recovery

Each invocation allocates `<output>/<algorithm>-<seed>-<uuid>/`. The default
output is `runs/`, ignored by Git. Archive successful runs before cleanup.

- `config.json` holds the validated, resolved input. `manifest.json` records
  settings, dependencies, platform, source revision and dirty flag when
  available, lock digest, paths, validation setup and actual training budget.
  A missing checkpoint entry means an incomplete run. Inspect errors and
  retry in a new directory. Git metadata can be null for exported sources.
- `final.zip` contains SB3's final model. Only open **trusted local runs**.
  SB3 deserializes Python objects. SHA-256 detects accidental file corruption
  and does not establish trust. `load_checkpoint` checks schema, environment,
  SB3 version, digests, training metadata and spaces. It raises `ValueError`
  for invalid or missing files. Use this API for inference. Exact resumption
  of a simulation and replay history is outside its scope.
- `metrics.jsonl` contains one event per completed training episode, validation
  or optimizer report. `step` counts training interactions, `length` counts
  episode interactions, `wall_s` and `cpu_s` are cumulative seconds since
  learning began, including validation. `weighted/*` are summed signed reward
  terms before SB3 timeout bootstrapping. Partial episodes are never counted.
  `train/*loss` comes from SB3. Use `--no-metrics` to disable JSONL.
- `--tensorboard` additionally writes scalars under `tensorboard/`, including
  one indicator per outcome. Both logs default to the run directory.
  `--log-dir PATH` moves them under `PATH/<run-id>/`.

```python
from apogee.training.checkpoint import load_checkpoint

model, config = load_checkpoint(run_dir)
action, _ = model.predict(observation, deterministic=True)
```

## Baseline command

```sh
.venv/bin/python -m apogee.training.train --config configs/default.json \
    --algorithm ppo --steps 100000 --seed 42 --eval-every 10000 --output runs
```

An initial 4096-step PPO check with validation every 1024 steps took 3.72 s
inside learning on Linux x86-64, AMD EPYC 9V45, Python 3.12.16, one Torch
thread, torch 2.15.0+cpu and SB3 2.9.2. Startup and save costs are excluded.
Use local timing and the run manifest for your own hardware.
