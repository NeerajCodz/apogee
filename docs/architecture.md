# Architecture

APOGEE starts with a 3D powered rocket landing task. MuJoCo owns the rigid-body simulation; a Gymnasium environment defines reset, observations, actions, rewards and episode outcomes. Training consumes the environment; evaluation uses a separate fixed-seed protocol. A future viewer reads simulation telemetry and does not drive physics.

```mermaid
flowchart TD
    Model["MuJoCo model"] --> Sim["Simulation"]
    Sim --> Env["Gymnasium environment"]
    Rewards["Reward components"] --> Env
    Env --> Train["Training"]
    Env --> Eval["Evaluation"]
    Sim --> Viewer["Future 3D viewer"]
```

Coordinate frames, units, thrust model, contact rules and success thresholds must be defined and tested before comparing trained agents. Keep task reward separate from evaluation success metrics. Favor a simple, measurable baseline before adding realism or domain randomization.
