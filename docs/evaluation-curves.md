# Learning curves across training seeds

Compare landing success at the same training budgets. This tool summarizes
existing evaluations. It cannot train policies or verify that the evaluation
episodes stayed out of training. Keep the original evaluation records, frozen
plan, model checkpoints and run manifests together for audit.

## Try a synthetic example

Save this as `plan.json`. A and B are fictitious. These numbers test reporting
and provide no evidence of a trained agent's performance.

```json
{
  "methods": ["A", "B"],
  "seeds": [1, 2],
  "steps": [10, 20],
  "episodes": ["left", "right"],
  "runs": [
    {"method": "A", "seed": 1, "checkpoints": [
      {"step": 10, "success": {"left": false, "right": false}},
      {"step": 20, "success": {"left": true, "right": false}}
    ]},
    {"method": "A", "seed": 2, "failure": "interrupted", "checkpoints": [
      {"step": 10, "success": {"left": true, "right": false}}
    ]},
    {"method": "B", "seed": 1, "checkpoints": []}
  ]
}
```

From the repository root with Python 3.12, run

```sh
PYTHONPATH=src python3 -m apogee.evaluation.curves plan.json > curves.json
PYTHONPATH=src python3 -m unittest discover -s tests -p test_evaluation_curves.py
```

At step 10, A scores 0 and 0.5 across two seeds. Its mean is 0.25 and its
between-seed sample standard deviation is about 0.354. Only seed 1 reaches
step 20. Its observed rate is 0.5, leaving A's planned two-seed mean anywhere
from 0.25 to 0.75. For B, seed 1 is explicitly unexecuted and seed 2 has no
record. Both curve points have null means.

## Input contract

Before training, freeze the four nonempty, duplicate-free lists. Use method
names and held-out episode IDs that identify the exact scenario and evaluation
seed. Use nonnegative integers for independent training seeds and strictly
increasing cumulative environment steps. Use the same IDs across methods.
Preselect the comparison budget to avoid choosing the best checkpoint afterward.

Add at most one run per method and seed. Supply one boolean per planned episode
for each reported checkpoint. Use true only for `landed` under the
[task contract](task-contract.md). Keep crashes, timeouts and out-of-bounds
episodes as false. If an evaluation breaks, omit that entire checkpoint and
supply a nonempty `failure` reason. Invalid values, duplicate keys or records,
and unplanned observations stop the CLI with a nonzero exit code.

## Read the JSON report

- Each method has a `runs` list with `missing_steps` and one status per seed.
  A missing entry is `missing`. Empty checkpoints explicitly mark `unexecuted`.
  A failure reason takes precedence and marks `failed`. Other runs are
  `partial` or `complete`. Valid observations survive later failures.
- Plot each method's `curve` using `step` and `observed_mean`. Show the seed
  count, distinguish incomplete points, and leave gaps where the mean is null.
  Each observed training seed has equal weight. Its sample reports success
  rate p and the descriptive spread of the fixed binary episodes,
  `episode_sd = sqrt(p * (1 - p))`. Episodes never increase the seed count.
- `between_seed_sd` uses the sample standard deviation of at least two seed
  rates. For a complete checkpoint with n ≥ 2 independent seeds,
  `hoeffding_95` gives a conservative pointwise 95% confidence interval for
  expected success on this fixed suite. Its radius is `sqrt(log(40) / (2*n))`,
  clipped at the unit interval. It can span [0, 1] for small samples.
  Coverage applies separately at each point and excludes uncertainty about
  other scenarios.
- `planned_mean_bounds` shows how far the planned mean could move by assigning
  every missing seed a rate of zero or one. Never rank methods by incomplete
  observed means. Recover the missing evidence or report the comparison as
  unresolved.
