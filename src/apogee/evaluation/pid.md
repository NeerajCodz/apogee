# PID debugging baseline

Use this deterministic policy to check the signs, timing and coordinate frames
of the bundled v0 simulation. It needs the `sim` extra and no display, saved
weights or training packages. From the repository root after the locked sync,
run the same fixed debug start in descent and hover modes.

```sh
.venv/bin/python - <<'PY'
from apogee.envs import RocketLandingEnv
from apogee.evaluation.pid import PIDController

with RocketLandingEnv(max_seconds=30) as env:
    for height in (None, 3.0):
        policy = PIDController(hover_height_m=height)
        obs, _ = env.reset(seed=42, options={"scenario": "debug"})
        while True:
            obs, _, terminated, truncated, info = env.step(policy(obs))
            if terminated or truncated:
                print(height, info["outcome"], round(info["time"], 2))
                break
PY
```

Call the policy once per control step. Create a fresh instance per episode
or call `policy.reset()` to clear its integral and previous speed. Set
`dt_s` to the actual control interval in seconds (default 0.05). The input
is the unscaled 13-value [task observation](../../../docs/task-contract.md),
with a body-to-world unit quaternion in wxyz order. Invalid shape, nonfinite
or out-of-range values and quaternion norm errors above 1e-6 raise
`ValueError`. The output is a float32 vector ordered as throttle, roll,
pitch, yaw. Each command saturates independently at ±1.

## Defaults

The frozen [PIDGains](pid.py) dataclass holds all gains and limits.
Pass a new instance via `gains=` to change them. Values and the control
interval must be positive and within the normal float32 range.

| Setting | Default | Meaning in the v0 scene |
| --- | --- | --- |
| Height gain | 1.2 /s | Turns height error into target vertical speed. A hover target must exceed the upright contact height of 1.2 m. |
| Speed limit and final descent speed | 0.8 and 0.22 m/s | Limit the target speed and keep descending near contact. Hover mode has no minimum speed. |
| Speed P, I, D | 5 /s, 0.5 /s², 0.1 | Track signed world Z speed with simulated gravity compensation. Differentiate measured speed, starting with zero derivative. |
| Integral limit | 0.4 m | Clamp accumulated speed error. Freeze accumulation when the error would drive throttle farther into saturation. |
| Horizontal P, D and slope limit | 0.08 /m, 0.16 s/m, 0.10 | Map pad-relative position and velocity to a limited horizontal slope in world axes. |
| Tilt P, D and spin damping | 12, 3.7 s/rad, 0.2 s/rad | Rotate the desired axis and angular velocity into body coordinates. Correct tilt and damp spin without choosing a yaw heading. |

The policy assumes the [v0 model](../../../assets/mujoco/README.md), near-upright
starts and the default control cadence. It reads no contact flags, simulator
internals, rewards or future observations. It can crash, exceed bounds or time
out. A sustained hover normally ends by timeout. Only the environment's
`landed` outcome counts as success. This baseline is specific to the synthetic
task and provides no evidence about real vehicles.

Run `.venv/bin/python -m pytest -q tests/evaluation/test_pid.py` for sign,
saturation, reset, input validation and headless episode checks.
