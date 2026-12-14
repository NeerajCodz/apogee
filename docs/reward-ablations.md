# Sparse versus shaped rewards · protocol v1

**Planned, unexecuted.** This protocol addresses [#49](https://github.com/NeerajCodz/apogee/issues/49).
Wait for the PPO pipeline (#9) and held-out evaluator (#13). Before any study
run, archive this protocol, the generated plan below, code SHA, lockfile, model
and resolved settings. If a prerequisite changes the design, version the
amendment before running. No training outcome is reported here.

## Question and interventions

Does rewarding progress improve final landing success compared with terminal
rewards alone? The **primary hypothesis** is a positive difference for
`progress` minus `sparse`. Secondary hypotheses predict that penalizing speed
or tilt separately improves success by reducing hard or tipped touchdowns.
Report all three contrasts even if their signs disagree with these predictions.

Use [the standalone reward function](../src/apogee/rewards/README.md) once per
control transition. Each arm pays +100 for landing, −100 for crash or leaving
bounds and −10 for timeout, once at episode end. Map `landed` to
`LandingOutcome.SUCCESS` and `crashed` to `LandingOutcome.CRASH`.

| Arm | Only additional term per transition |
| --- | --- |
| sparse | Zero |
| progress | Previous minus current 3D distance to pad in metres |
| speed | −0.05 × speed in m/s × elapsed seconds |
| tilt | −0.1 × tilt in radians × elapsed seconds |

Explicitly zero all other weights, including time, fuel and control effort.
Use actual elapsed simulation time on a shortened terminal step.

## Fixed budget and data split

- Train fresh CPU PPO policies with the locked Stable-Baselines3 version, one
  environment, `MlpPolicy`, separate two-layer 64-unit tanh actor and critic,
  learning rate 0.0003, discount 0.99, GAE λ 0.95, clipping 0.2, batch size 64,
  10 epochs and 1,024 transitions per rollout. Keep remaining library defaults
  fixed. Use the same 13-value observation order from the [task contract](task-contract.md)
  and disable observation and reward normalization.
- Each of 4 arms gets the same 8 independent training seeds. Within each seed,
  match initial weights and the reset sequence by episode index across arms.
  Run 128 rollouts per policy (131,072 control transitions), totaling
  **4,194,304 training transitions**. Save after updates at 32, 64, 96 and 128
  rollouts. No early stopping, tuning on the suite or best-checkpoint selection.
- Use v1 contact and outcome rules, 0.01 s physics steps, 0.05 s control,
  a 20 s timeout and world bounds |x|, |y| ≤ 10 m and 0 ≤ z ≤ 10 m.
  Start upright with zero angular and horizontal velocities. Use a dedicated
  NumPy PCG64 stream per training seed to draw independent uniform initial
  `(x, y, z, vz)` in order from [−1.5, 1.5] m, [−1.5, 1.5] m,
  [2.5, 4.5] m and [−1, 0] m/s. Reject exact held-out tuples.
- After training, evaluate every saved checkpoint deterministically in a
  separate environment. Use the 36 fixed starts below in product order
  (last coordinate varies fastest). Episode `eval-9000` uses reset seed 9000,
  and so on. Apply each tuple before computing the first observation. Keep
  these IDs and seeds out of training. Budget **4,608 evaluation episodes**
  separately.

## Verify the plan without training

From the repository root, run this Python 3.12 check. It prints a JSON plan
with explicitly unexecuted runs. Archive a copy before recording observations.

```sh
PYTHONPATH=src python3 - <<'PY'
import json
from dataclasses import asdict
from itertools import product

from apogee.rewards import RewardConfig

arms = {
    "sparse": {},
    "progress": {"progress": 1},
    "speed": {"speed": 0.05},
    "tilt": {"tilt": 0.1},
}
base = dict(
    success=100, crash=100, out_of_bounds=100, timeout=10,
    progress=0, speed=0, tilt=0, angular_speed=0, time=0,
    control_effort=0, fuel=0,
)
for extra in arms.values():
    weights = base | extra
    assert asdict(RewardConfig(**weights)) == weights

seeds = [11, 23, 37, 53, 71, 89, 107, 131]
steps = [32768, 65536, 98304, 131072]
xy = (-1, 0, 1)
starts = list(product(xy, xy, (2.5, 4.5), (-1, 0)))
episodes = [f"eval-{9000 + i}" for i in range(len(starts))]
runs = [dict(method=m, seed=s, checkpoints=[]) for m, s in product(arms, seeds)]
assert len(set(seeds)) == len(seeds) == 8 and max(seeds) < 9000
assert len(set(starts)) == len(starts) == 36
assert steps == [1024 * n for n in (32, 64, 96, 128)]
assert len(runs) * steps[-1] == 4194304
assert len(runs) * len(steps) * len(episodes) == 4608
plan = dict(
    methods=list(arms), seeds=seeds, steps=steps, episodes=episodes, runs=runs,
)
print(json.dumps(plan))
PY
```

## Analysis and failures

- Score each episode `true` only for `landed`. Crash, timeout and out-of-bounds
  are valid `false` observations. For each completed checkpoint record `step`
  and a `success` map of all 36 IDs to booleans. Save raw outcomes, contact
  speeds, tilt, commands, hardware, checkpoints and hashes alongside the plan.
- The endpoint is success fraction at **131,072 transitions**. Compute each
  shaped arm's difference from sparse within each seed, then average the eight
  paired differences in percentage points. Show the individual differences.
  Earlier checkpoints describe learning curves only. Training return cannot
  substitute for landing outcomes.
- At every step report observed seed count, equally weighted mean success and
  between-seed sample SD when at least two seeds are present. For complete arms
  give pointwise 95% Hoeffding intervals, mean ± √(ln(40)/(2 × 8)), clipped to
  [0, 1]. These describe a single arm on the fixed suite. Treat contrasts as
  descriptive and avoid significance claims or generalization to unseen suites.
- Record broken training or evaluation, including non-finite output, with a
  `failure` reason. Omit the entire affected checkpoint, retain earlier valid
  observations and keep all planned seeds. Never replace a failed seed. With
  sum of observed seed rates S and m missing seeds, show bounds [S/8, (S+m)/8].
  If either final arm is incomplete, mark its comparison unresolved. Publish
  failures, missing runs and deviations with the report.
