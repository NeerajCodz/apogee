# Evaluation

Use the [fixed-grid benchmark](benchmark.md) for comparisons. It evaluates
random actions, the [PID controller](pid.md) or a trusted local checkpoint
on the same [36 held-out starts](suite.md). Only a `landed` episode counts
as success. Report failure rates, first-contact measurements and elapsed
time alongside the landing fraction. For comparisons across training
seeds, see [learning curves](../../../docs/evaluation-curves.md).

## Headless random policy check

The random runner draws starts from the environment's reset distributions
and samples actions uniformly. From the repository root, install the locked
dependencies and run five episodes without a display.

```sh
uv sync --locked --extra sim --extra train --extra dev
.venv/bin/python -m apogee.evaluation.random_policy --seed 42 --episodes 5 --scenario evaluation --max-seconds 30
```

The runner prints JSON to stdout. Use `--scenario train`, `evaluation` or
`debug`. The time limit must be a positive multiple of 0.01 s. Invalid
arguments produce a nonzero exit status and a diagnostic on stderr.

Episode `i` uses reset seed `seed + 2*i` and action seed `seed + 2*i + 1`,
starting at `i = 0`. Both must fit in unsigned 32 bits. Each record includes
both seeds, return, termination and truncation flags, outcome, control-step
count and simulation time. The `outcome_counts` field summarizes observed
outcomes. Identical seeds should reproduce trajectories on the same software
and hardware stack. Results near thresholds can change across platforms.

Run `.venv/bin/python -m pytest -q tests/evaluation` to verify both paths.
