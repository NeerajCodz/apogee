# Architecture

APOGEE uses a single MuJoCo scene for a synthetic 3D landing task. The
[Gymnasium environment](../src/apogee/envs/README.md) defines the episode.
Policies choose actions, and only the environment decides when the episode
ends and why. The [v1 task contract](task-contract.md) defines units, frames,
timing and outcome precedence.

```mermaid
flowchart LR
    Config["Resolved config"] --> Env["Gymnasium environment"]
    Policy["Policy"] -->|Action| Env
    Env -->|Controls| Model["MuJoCo scene"]
    Model -->|State and contacts| Env
    Env -->|Transition and outcome| Reward["Reward function"]
    Reward -->|Signed terms| Env
    Env -->|Observation and reward| Train["CPU training"]
    Train -->|Checkpoint| Policy
    Env -->|Episode records| Eval["Held-out evaluation"]
    Env -->|State samples| Capture["Recorder"]
    Capture -->|Telemetry v1| Viewer["Replay viewer"]
```

## One interaction

1. The environment validates four normalized commands and maps them to
   the [scene's physical controls](../assets/mujoco/rocket_landing.xml).
   Every environment instance owns a separate MuJoCo model and simulation
   state. The scene contains no policy.
2. MuJoCo advances one physics step at a time. The environment refreshes
   contacts, records the first detected contact and checks for an outcome
   after each step. A terminal event shortens the control interval.
3. The [reward function](../src/apogee/rewards/README.md) receives one
   transition with the actual elapsed time. The environment returns the
   observation, total reward, termination and truncation flags, and
   diagnostics. A reset is required after either flag becomes true.

## Where the results go

| Path | Inputs | Outputs |
| --- | --- | --- |
| [CPU training](../src/apogee/training/README.md) | [Resolved settings](configuration.md), training seed and training resets | Run directory with config, manifest, checkpoint and optional logs |
| [Evaluation](../src/apogee/evaluation/benchmark.md) | Random actions, the [PID policy](../src/apogee/evaluation/pid.md) or a trusted local checkpoint on the [same 36 starts](../src/apogee/evaluation/suite.md) | JSON episode records and aggregate outcome, effort and contact metrics |
| [Capture](../src/apogee/simulation/capture.md) | One seeded random rollout | Manifest, [telemetry v1](telemetry/v1.md) and optional MP4 |
| [Replay](../apps/viewer/README.md) | A local telemetry recording | Interpolated display of recorded poses and outcomes |

Use the training monitor to follow one run. Use a separate evaluation
environment for comparisons. A policy can earn progress reward and still
crash, so report the fraction classified as `landed` alongside all failure
modes. Replay interpolation has no effect on physics or scoring. See
[development checks](development.md) for tests of each boundary.
