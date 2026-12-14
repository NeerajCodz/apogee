# Experiment configuration

The [v1 schema](../src/apogee/configuration/schema.py) defines simulation
timing, task thresholds, reward weights and CPU training settings. Start
with [the complete JSON file](../configs/default.json) or `default_config()`.
All fields are required when loading a file. Run this example from the
repository root in the [development environment](development.md).

```python
import gymnasium as gym
import apogee.envs
from apogee.configuration import load_config

config = load_config(
    "configs/default.json",
    {
        "training.seed": 123,
        "task.max_episode_steps": 400,
    },
)
with gym.make("Apogee/RocketLanding-v0", config=config) as env:
    obs, info = env.reset(seed=config.training.seed)
    assert env.unwrapped.max_seconds == 20.0
    assert env.observation_space.contains(obs)
```

The parser validates the base file before applying typed, dotted overrides
and validates the result again. Unreadable files, malformed JSON, duplicate,
missing or unknown fields, invalid types, nonfinite values and unsupported
versions raise `ConfigError`. `resolve_config` leaves the input mappings
unchanged. `save_config(config, path)` overwrites the specified file, so
choose a fresh destination when archiving a manual experiment.

## Fields and defaults

| Section | Field | Meaning and units | Default |
| --- | --- | --- | --- |
| root | schema_version | Integer version | 1 |
| simulation | physics_dt_s | Positive seconds per physics step | 0.01 |
| simulation | control_substeps | Positive integer physics steps per control action | 5 |
| task | max_episode_steps | Positive integer control steps per episode | 1000 |
| task | landing_radius_m | Positive horizontal offset limit in m | 1.0 |
| task | max_horizontal_speed_m_s | Nonnegative horizontal speed limit in m/s | 0.5 |
| task | max_vertical_speed_m_s | Nonnegative absolute vertical speed limit in m/s | 0.5 |
| task | max_landing_tilt_rad | Tilt limit from 0 to π rad | π/18 |
| task | max_angular_speed_rad_s | Nonnegative angular speed limit in rad/s | 0.2 |
| task | stable_contact_s | Positive supported contact duration in s | 0.25 |
| reward | progress, speed, tilt, angular_speed, control_effort, fuel, time | Nonnegative weights in [term-specific units](../src/apogee/rewards/README.md) | 1, 0.05, 0.1, 0.02, 0.01, 0, 0.01 |
| reward | success, crash, out_of_bounds, timeout | Nonnegative weights per event | 100, 100, 100, 10 |
| training | algorithm | `ppo`, `sac` or `td3` | `ppo` |
| training | device | `cpu` only | `cpu` |
| training | seed | Integer from 0 to 4294967295 | 42 |
| training | total_timesteps | Positive integer training interactions across episodes | 100000 |

## Runtime checks

The configured episode horizon equals `physics_dt_s × control_substeps ×
max_episode_steps`. With the file defaults this gives **50 s**. Direct
construction without a config uses **30 s**. Only the latter accepts
`max_seconds`, which must span a positive whole number of physics steps.
The environment also checks MuJoCo numerical limits and rejects nonzero
`reward.fuel` because the scene has no propellant model. The reward
function supplies the signs for penalties. Record any custom world
`bounds`, reset options and action-space seeds separately from the schema.

The [training CLI](../src/apogee/training/README.md) accepts `--algorithm`,
`--seed` and `--steps` overrides. It reserves 9000–9035 for the held-out
grid and 9040 for monitoring. PPO requires a budget with a divisor in
[2, 1024] for whole rollouts. [SAC and TD3](../src/apogee/training/offpolicy.md)
require at least 18 interactions. These constraints apply when running the
trainer. Loading an otherwise valid config does not certify a training run.

## Run artifacts

Each training invocation creates a unique directory under `--output`
(default `runs/`). Preserve the following together.

- `config.json` contains the resolved v1 settings. `manifest.json` records
  algorithm settings, actual budget, system and dependency information,
  validation settings, log location and source revision where available.
  Exported source trees can lack Git metadata. Record the source SHA separately
  in that case.
- `final.zip` is the inference checkpoint. A completed manifest includes
  its digest and step count. Treat a missing checkpoint entry as incomplete.
  Load only trusted local runs. Digests can detect corruption.
- `metrics.jsonl` records training events unless disabled. `--tensorboard`
  adds event files. Both go to the run directory or a matching directory
  under `--log-dir`.
- Save a [benchmark report](../src/apogee/evaluation/benchmark.md) in a
  new file and retain the grid manifest. Evaluate a saved policy using its
  own run directory. For random and controller comparisons, pass that run's
  `config.json` to match timing and task settings.

See the [schema tests](../tests/test_configuration.py),
[environment integration](../tests/envs/test_configured.py) and
[training and reload tests](../tests/training/test_train.py).
