# Experimental Gymnasium environment

Import `apogee.envs` to register `Apogee/RocketLanding-v0`. With the locked
`sim` and `dev` extras installed, run `.venv/bin/python -m pytest -q tests/envs`
from the repository root. Each instance owns its MuJoCo model, data and reset
RNG. There is no display requirement or built-in render mode. The bundled XML
must match the [source scene](../../../assets/mujoco/rocket_landing.xml).

```python
import gymnasium as gym
import apogee.envs
from apogee.configuration import load_config

config = load_config("configs/default.json", {"task.max_episode_steps": 400})
with gym.make("Apogee/RocketLanding-v0", config=config) as env:
    obs, info = env.reset(seed=17, options={"scenario": "debug"})
    obs, reward, terminated, truncated, info = env.step([-1, 0, 0, 0])
```

## Actions and observations

The action space is a float32 Box of shape `(4,)`, ordered as throttle, roll,
pitch, yaw. The simulator accepts real arrays or lists with the same shape
and values in [−1, 1]. It rejects out-of-range, malformed and nonfinite
commands before advancing time. Normalized throttle −1, 0 and +1 request
0, 90 and 180 N along body +Z respectively. Each signed torque input scales
linearly to ±10 N·m about body X, Y or Z. Zero torque is neutral. An all-zero
action requests half thrust. The XML also limits each actuator independently.

The observation is an unscaled float32 Box of shape `(13,)`. The pad centre
is the world origin and +Z points up. Position refers to the centre of mass.

| Slice | Meaning | Range |
| --- | --- | --- |
| `0:3` | Pad-relative world XYZ position, m | Finite float32 |
| `3:6` | World XYZ velocity, m/s | Finite float32 |
| `6:10` | Body-to-world unit quaternion, wxyz | Each component in [−1, 1] |
| `10:13` | World XYZ angular velocity, rad/s | Finite float32 |

Only the quaternion is normalized. Its first nonzero component is made
positive, including when w = 0. No running statistics, future information
or terminal labels enter the vector. The positional limits of the task are
checked after integration, so the terminal observation can cross them.

## Resets

Call `reset(seed=..., options=...)` before the first step and after any
terminal transition. Reset clears physics state, controls, time, contact
history and counters. By default the initial orientation is upright with
zero linear and angular velocity.

| `options["scenario"]` | X, Y (m) | Z (m) |
| --- | --- | --- |
| `train` (default) | Independent uniform [−0.5, 0.5) | Uniform [3, 4) |
| `evaluation` | Independent uniform [−0.5, 0.5) | Uniform [4.5, 5.5) |
| `debug` | Both zero | Fixed at 3 |

For train and evaluation, override `position` (world m), `velocity` (world m/s)
or `attitude` (intrinsic XYZ Euler angles in radians, each within ±π). Use
a three-vector for a fixed value or two three-vectors for lower and upper
bounds. Each nonconstant range draws independent uniforms on the Gymnasium
RNG in position, velocity, attitude order. Equal endpoints fix an axis.
For a fixed benchmark, pass exact starts in a separate evaluation instance
and save the options and seeds with the run. Custom ranges can overlap, so
the experiment owns split separation.

```python
options = {
    "scenario": "train",
    "position": ((-1, -1, 3), (1, 1, 4)),
    "velocity": ((0, 0, -1), (0, 0, 0)),
    "attitude": ((-0.05, -0.05, 0), (0.05, 0.05, 0)),
}
```

Unknown keys, reversed or nonfinite ranges, starts outside the world bounds
and sampled contact with the pad or ground raise `ValueError`. No silent
resampling occurs. For reproducibility, compare seeded runs on one software
and hardware stack. Tests use 1e−6 absolute and relative tolerance for
float32 observations. Contact timing and outcomes near thresholds may vary
across platforms.

## Timing and outcomes

The [v1 config](../../../docs/configuration.md) controls physics timestep,
positive integer substeps, task thresholds, control-step budget and reward
weights. Its example defaults use 0.01 s × 5 per action for up to 1,000
actions (50 s). Without a config the legacy horizon is 30 s and
`max_seconds` can replace it with a positive whole number of physics steps.
Combining `config` and `max_seconds` raises `ValueError`. The optional constructor
argument `bounds=(20, -2, 30)` gives the absolute X/Y limit, minimum Z and
maximum Z in metres. Save this separately if overridden. Use the scene's
implicitfast integrator and default MuJoCo solver settings. Changing the
timestep requires renewed stability checks.

Each action is held until the control interval ends or one outcome occurs.
The following order resolves ties at a physics step.

1. **crashed** covers ground, body or pad-side contact, and unsafe foot
   contact on the pad. Default inclusive limits are 1 m horizontal offset,
   0.5 m/s horizontal speed, 0.5 m/s absolute vertical speed, 10° tilt and
   0.2 rad/s angular speed. Comparisons use simulator precision with 1e−12
   relative tolerance.
2. **landed** requires continuous safe contact with the pad top for 0.25 s
   measured from the first supported sample. At each sample the sum of
   supporting foot normal forces must reach 5% of body weight. Loss of
   support restarts the clock. This is a provisional simulation criterion.
3. **out_of_bounds** means a centre-of-mass coordinate left the closed box.
4. **timeout** alone sets `truncated=True`. Other outcomes set `terminated=True`.

Step info contains `time` in elapsed simulation seconds, `outcome` or `None`,
and `first_contact` as `None` or a snapshot with `time` and the 13-component
`observation` in simulator precision. This is the first detected contact
after a physics substep, with no interpolation between samples. Use it to
distinguish impact from later settling.

The [reward function](../rewards/README.md) runs once per action using the
actual elapsed interval, including shortened terminal steps. `reward_raw`
and `reward_weighted` expose individual terms. Control effort is a proxy.
This scene has no propellant model and rejects nonzero fuel weights.
A MuJoCo integration warning raises `RuntimeError` and requires a reset.
Only a `landed` outcome counts as success. Neither a high return nor a
successful simulated episode establishes real-world performance.
