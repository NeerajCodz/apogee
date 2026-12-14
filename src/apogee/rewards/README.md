# Reward shaping

`compute_reward` is a pure function. The [environment](../envs/README.md)
owns physics, contact classification and episode state.
Use `LandingState` for a state and `RewardTransition` for each control step.
Position is pad-relative in world axes (m), velocity is world-relative (m/s),
angular velocity is world-relative (rad/s), and tilt is the angle from world +Z
of the rocket's body +Z axis (radians in [0, π]). Actions are
`[throttle, roll, pitch, yaw]` in `[-1, 1]`, where throttle fraction
is `(action[0] + 1) / 2`. The environment passes the actual elapsed
control interval as `dt_s`, including a shortened final step.

`step` computes reward once per action. The returned `info` dictionary
includes `reward_raw`, `reward_weighted` and `outcome`. The reward equals
the sum of the weighted terms. A terminal outcome contributes exactly once.
Further steps raise `RuntimeError` until reset. Direct callers of
`compute_reward` must enforce that lifecycle themselves.

| `info["outcome"]` | Active event term | Gymnasium flag |
| --- | --- | --- |
| `None` | None | Neither |
| `landed` | `success` | `terminated` |
| `crashed` | `crash` | `terminated` |
| `out_of_bounds` | `out_of_bounds` | `terminated` |
| `timeout` | `timeout` | `truncated` |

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

Set finite, nonnegative weights in the [configuration](../../../docs/configuration.md)
under `reward`. Zero disables a term's contribution while preserving its raw
diagnostic. These defaults are provisional. The scene has no propellant
model, so the environment requires `reward.fuel = 0`. Control effort measures
command intensity. The standalone function accepts an optional nonnegative
`fuel_consumed_kg` and requires it for a nonzero fuel weight. Its result
sets `fuel_observed` when consumption is supplied.

## Detecting reward hacking

A fast approach can earn progress before an unsafe impact. Discounting
can also favor early progress followed by later retreat. A policy might
hover until timeout because that penalty is smaller than the crash penalty.
The time cost discourages waiting but cannot rule it out.

Use the [fixed-grid benchmark](../evaluation/benchmark.md) to check the
behavior independently of return. Only `landed` counts toward
`summary.rates.landed`. Compare all four outcome rates on the same starts,
then inspect speed, tilt and offset at first contact. A settled pose can
conceal impact speed. Missing contact stays null. Keep the grid out of
tuning and preserve the [study protocol](../../../docs/reward-ablations.md)
when comparing shaping choices.

Run standalone checks and then integration tests from the repository root.

```sh
PYTHONPATH=src python -m unittest discover -s tests/rewards -v
.venv/bin/python -m pytest -q tests/envs
```
