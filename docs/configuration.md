# Experiment configuration

The version 1 configuration is an initial, strict Python contract for future
simulation, task, reward and training components. Those components do not yet
consume it, and the numerical values are provisional engineering defaults, not
validated physics or evidence of a trained policy. All parameters are required
in a loaded file. See [`configs/default.json`](../configs/default.json) for a
complete example, or generate one with `default_config()`.

```python
from apogee.configuration import default_config, load_config, save_config

save_config(default_config(), "example.json")
# Dotted override values are already typed Python values; overrides win over the file.
config = load_config("example.json", {"training.seed": 123})
save_config(config, "resolved.json")
```

`save_config` overwrites its target; callers must choose a unique run path.
Loading malformed JSON, unsupported schema versions, duplicate, absent or unknown fields,
unknown overrides, invalid types, non-finite numbers and out-of-range values
raises `ConfigError`. The full file must be valid before overrides; overrides
cannot hide a missing or invalid field. No input mapping is mutated.

| Section | Field | Unit / meaning | Example default |
| --- | --- | --- | --- |
| root | schema_version | version integer | 1 |
| simulation | physics_dt_s | seconds per physics step, > 0 | 0.01 |
| simulation | control_substeps | physics steps per control action, positive integer with finite control interval | 5 |
| task | max_episode_steps | control steps, positive integer | 1000 |
| task | landing_radius_m | maximum horizontal pad offset in metres, > 0 | 1.0 |
| task | max_horizontal_speed_m_s | maximum touchdown horizontal speed, m/s, >= 0 | 0.5 |
| task | max_vertical_speed_m_s | maximum absolute touchdown vertical speed, m/s, >= 0 | 0.5 |
| task | max_landing_tilt_rad | tilt threshold in radians, 0 to pi | pi/18 |
| task | max_angular_speed_rad_s | angular speed threshold, rad/s, >= 0 | 0.2 |
| task | stable_contact_s | supported contact duration in seconds, > 0 | 0.25 |
| reward | progress, speed, tilt, angular_speed, control_effort, fuel, time | finite nonnegative weights | 1, 0.05, 0.1, 0.02, 0.01, 0, 0.01 |
| reward | success, crash, out_of_bounds, timeout | finite nonnegative event weights | 100, 100, 100, 10 |
| training | algorithm | `ppo`, `sac`, or `td3`; selection does not implement these algorithms | `ppo` |
| training | device | only `cpu` accepted in this initial schema | `cpu` |
| training | seed | integer from 0 to 4294967295 for Stable-Baselines3 | 42 |
| training | total_timesteps | positive control-step budget | 100000 |

Version 1 is intentionally CPU-only; support for local accelerators needs an
explicit future schema change. Baseline task thresholds are candidates to be
validated against the eventual model. No fixed external config file, GPU, or
graphics backend is required to use this parser.

Reward field names and values match the standalone reward function's
`RewardConfig` from the reward implementation PR. The weights are nonnegative:
the reward implementation applies negative raw values for crash, timeout and
out-of-bounds events. After that implementation is available, callers may use
`RewardConfig(**dataclasses.asdict(config.reward))`. This parser does not itself
invoke the reward function; a compatibility test runs when it is installed.
