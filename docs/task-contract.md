# APOGEE 3D landing task contract (v1)

The [experimental Gymnasium environment](../src/apogee/envs/README.md)
implements this contract as `Apogee/RocketLanding-v0`. The Gymnasium ID and
task document have separate version numbers. Record both, the scene revision
and resolved settings in experiments. Version any change to these definitions.
The numerical defaults describe a simplified simulation.

## Frames and physical units

Both frames are right-handed. World +Z points up. World X and Y are fixed
horizontal axes with no geographic reference. Gravity is (0, 0, −9.81) m/s².
The origin is the centre of the stationary pad's top surface. The 10 m × 10 m
pad spans [−5, 5] m on X and Y at z = 0. The surrounding plane is at z = −0.05 m.
The landing success radius is smaller than the pad.

Use SI units throughout. Position refers to the centre of mass (COM) in m,
velocity to COM velocity in m/s, angle to rad, angular velocity to rad/s
and time to s. In the [v0 scene](../assets/mujoco/rocket_landing.xml), the
body origin coincides with the COM. Body +Z points toward the nose. The
upright reference orientation aligns all body and world axes. The 10 kg
body has principal inertias (3.4895833333, 3.4895833333, 0.3125) kg·m². The
cylinder is 2 m long with radius 0.25 m. Its four spherical feet have radius
0.10 m and centres 1.10 m below the COM, 0.45 m from the axis. Upright foot
contact with the pad begins at a COM height of about 1.20 m.

## Orientation, transforms and vectors

The unit quaternion `q_WB = (w, x, y, z)` is scalar first and maps body to
world. Positive rotations follow the right-hand rule. Compare rotations
accounting for the equivalence of `q` and `-q`. Reject nonfinite or zero
quaternions before normalization. The observation makes the first nonzero
component positive, including when w is zero.

| Quantity | Body to world | World to body |
| --- | --- | --- |
| Vector | `v_W = R(q_WB) v_B` | `v_B = R(q_WB)^T v_W` |
| Point | `p_W = p_WB + R(q_WB) p_B` | `p_B = R(q_WB)^T (p_W - p_WB)` |

Here `p_WB` locates the body origin in world coordinates. Both linear and
angular velocities use world axes. MuJoCo's object velocity places angular
components first. The environment reorders them for the observation.
Check transforms in both directions using the [frame tests](../tests/test_frame_contract.py).
With `s = sqrt(1/2)`, these examples fix the direction and sign.

| Quaternion wxyz | Body vector | World vector |
| --- | --- | --- |
| (1, 0, 0, 0) | (0, 0, 1) | (0, 0, 1) |
| (s, 0, s, 0) | (0, 0, 1) | (1, 0, 0) |
| (s, 0, 0, s) | (1, 0, 0) | (0, 1, 0) |

Keep [rendering transforms](telemetry/v1.md) at the display boundary.

## Timing and control

The default physics timestep is 0.01 s. Hold each action for five physics
steps, giving 0.05 s per control interval. Use a positive finite physics
timestep and positive integer substep count. Record the interval, the
`implicitfast` integrator, solver settings and MuJoCo version. Check stability
again when changing the timestep. Simulation time advances with physics steps
independently of wall time.

The continuous float32 action has shape `(4,)` and order
`[throttle, roll, pitch, yaw]`. Each entry lies in [−1, 1]. Reject invalid
shapes, nonfinite inputs and out-of-range commands before advancing. The
main motor maps the throttle fraction `(throttle + 1) / 2` to 0–180 N along
body +Z. Its world force is `R(q_WB) (0, 0, F)`. Roll, pitch and yaw command
signed torques up to ±10 N·m around body +X, +Y and +Z respectively. These
idealized site motors act at the COM. The XML independently limits each
physical command.

After each physics step, refresh the state and contacts and check for an
outcome. Stop at the first terminal or truncated substep. Compute the
observation and [reward](../src/apogee/rewards/README.md) once per action,
using the actual elapsed interval. Record the first detected contact time
and state separately from the final state.

## Initial task state and observations

Call `reset` before stepping. Each reset clears simulator state, actions,
time, contact history and episode counters. Default starts are upright with
zero linear and angular velocity. The fixed `debug` start is (0, 0, 3) m.
Training draws X and Y independently and uniformly in [−0.5, 0.5) m and
Z in [3, 4) m. The `evaluation` reset distribution changes Z to [4.5, 5.5) m.
The [fixed benchmark](../src/apogee/evaluation/suite.md) supplies explicit
starting positions, velocities and seeds. Reset samples must be in bounds
and clear of the pad and ground. Record overrides and seeds, including a
separate action-space seed if sampling actions.

The policy receives a finite float32 vector of shape `(13,)`, in order
`[p_W - p_pad, v_W, q_WB, omega_W]` with lengths 3, 3, 4 and 3. Only the
quaternion is normalized. The simulator also tracks the pad pose, time
and contact state. The observation excludes those diagnostics and future
information. No fuel or sensor channel is synthesized.

## Episode outcomes and success

Until the episode ends, `info["outcome"]` is `None`. Apply the following
rules in order at each physics step. The first match wins, including ties
at the time limit.

1. **crashed** covers ground, body or pad-side contact and unsafe foot
   contact on the pad. Safe limits are horizontal COM offset ≤ 1 m,
   horizontal speed ≤ 0.5 m/s, absolute vertical speed ≤ 0.5 m/s,
   tilt ≤ 10° and angular speed ≤ 0.2 rad/s. Tilt is
   `acos(clamp(dot(R(q)e_z, e_z), -1, 1))`. Angular speed is the norm of
   world angular velocity. Use simulator precision and 1e−12 relative
   tolerance for inclusive comparisons.
2. **landed** requires safe foot contact on the pad top with total normal
   force at least 5% of body weight continuously for 0.25 s. The clock starts
   at the first supported sample and resets on loss of support. Contact
   alone or a COM directly over the pad is insufficient.
3. **out_of_bounds** occurs when the COM leaves the closed world box.
   Defaults are ±20 m in X and Y and [−2, 30] m in Z.
4. **timeout** occurs at the time limit. Direct construction defaults to
   30 s. The [default config](configuration.md) specifies 1,000 control
   steps, or 50 s at the default cadence.

The first three outcomes set only `terminated`. Timeout sets only
`truncated`. Pay one terminal event on the final transition. Any further
step requires a reset. Only `landed` counts as success.

## Reproduce four outcomes

Run from the repository root after [setup](development.md). The first two
cases share the same starting state. The shorter deadline interrupts the
support interval one physics step before the landing.

```sh
env -u DISPLAY .venv/bin/python - <<'PY'
import gymnasium as gym
import apogee.envs

cases = [
    (0.29, (0, 0, 1.21), (0, 0, -0.1), "landed"),
    (0.28, (0, 0, 1.21), (0, 0, -0.1), "timeout"),
    (0.01, (0, 0, 1.205), (0, 0, -1), "crashed"),
    (0.01, (20, 0, 3), (1, 0, 0), "out_of_bounds"),
]
for seconds, position, velocity, expected in cases:
    with gym.make("Apogee/RocketLanding-v0", max_seconds=seconds) as env:
        env.reset(seed=17, options={"position": position, "velocity": velocity})
        for _ in range(6):
            obs, reward, ended, capped, info = env.step([-1, 0, 0, 0])
            if ended or capped:
                break
        assert info["outcome"] == expected
        assert ended != capped and capped == (expected == "timeout")
        print(expected, round(info["time"], 2))
PY
```

The [registered task tests](../tests/envs/test_contract.py) also cover
off-pad contact, shortened intervals, ties, terminal rewards, independent
instances and repeated close. See [contact fixtures](../tests/envs/test_rocket.py)
for tipped, body and unsupported contacts. Reproduce seeded trajectories
on the same software and hardware stack. Small changes near thresholds
can alter which step first detects an impact.

## Assumptions and deferred work

The model assumes rigid-body physics, idealized direct control and a flat,
stationary pad. It omits aerodynamics, wind, fuel mass changes, engine lag,
actuator faults, sensor noise and terrain variation. Control effort measures
command usage. The scene cannot measure propellant consumption. Introduce
any extensions with explicit versions and tests. The simulation establishes
no real-world flight performance.
