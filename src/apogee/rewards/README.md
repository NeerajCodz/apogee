# Reward shaping

`compute_reward` is a pure, standalone 3D reward function; it does **not**
step the simulator, infer landing success or implement the Gymnasium environment.
Use `LandingState` for a state and `RewardTransition` for each control step.
Position is pad-relative in world axes (m), velocity is world-relative (m/s),
angular velocity is world-relative (rad/s), and tilt is the angle from world +Z
of the rocket's body +Z axis (radians in [0, π]). Actions are
`[throttle, roll, pitch, yaw]` in `[-1, 1]`, where physical normalized throttle
is `(action[0] + 1) / 2`. `dt_s` is the control timestep, not the physics step.

The environment decides outcome and supplies a `LandingOutcome` only on the
transition ending an episode. **It must call the function once per transition
and never step again after termination or truncation**; the stateless reward
function cannot itself prevent repeated terminal awards if passed the same
terminal transition again. Timeout is explicitly distinct from crash and is
normally a truncation. Evaluation success must come from the environment's
landing criteria, not a threshold on summed reward.

## Components and units

| Term | Signed raw value | Weight units / default |
| --- | --- | --- |
| `progress` | Previous minus current 3D pad distance, m | reward/m, 1 |
| `speed` | −current speed × dt, m | reward/m, 0.05 |
| `tilt` | −tilt × dt, rad·s | reward/(rad·s), 0.1 |
| `angular_speed` | −angular speed × dt, rad | reward/rad, 0.02 |
| `control_effort` | −(throttle² + roll² + pitch² + yaw²) × dt, s | reward/s, 0.01 |
| `fuel` | −fuel consumed in this transition, kg | reward/kg, 0 |
| `time` | −dt, s | reward/s, 0.01 |
| `success` | +1 for success, otherwise 0 | reward/event, 100 |
| `crash` | −1 for crash, otherwise 0 | reward/event, 100 |
| `out_of_bounds` | −1 for out-of-bounds, otherwise 0 | reward/event, 100 |
| `timeout` | −1 for timeout, otherwise 0 | reward/event, 10 |

Weights are nonnegative finite numbers and are provisional, **not tuned or
validated**. Every term has a signed unweighted value and weighted value in the
result, with their sum as `total`. `fuel_observed` indicates whether actual
fuel consumption was supplied. If fuel's weight is nonzero, the caller must
supply nonnegative `fuel_consumed_kg`; control effort is only a proxy and is
never called fuel. Timestep integration makes rate costs scale with elapsed time;
progress and terminal terms are per transition and per event respectively.

## Diagnostics and limitations

The default time cost penalizes indefinite hovering, but no reward design by
itself rules out reward hacking. Distance progress may reward moving near the
pad before crashing, and rate penalties/large terminal weights can create
unintended incentives. In particular, the distance difference is *not* claimed
to preserve optimal policies for discounted RL. Compare sparse and shaped
rewards on held-out seeds, assess crash/timeout and touchdown metrics separately,
and tune only after the environment and baseline evaluation exist.

Run the dependency-free checks from the repository root:

```sh
PYTHONPATH=src python -m unittest discover -s tests/rewards -v
```

Integration with environment `info`, episode lifecycle and an actual propellant
model are future work and need their own tests before closing the relevant
integration issues.
