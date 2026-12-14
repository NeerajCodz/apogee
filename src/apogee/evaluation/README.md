# Evaluation

## Headless random policy baseline

The random policy samples each action uniformly from the experimental 3D
Gymnasium environment's `Box` action space. It makes no rendering calls, needs
no GPU, and is a debugging baseline rather than a trained or successful agent.
Install the simulation dependencies and run from the repository root:

```sh
uv sync --locked --extra sim --extra dev
uv run python -m apogee.evaluation.random_policy --seed 42 --episodes 5 --scenario evaluation --max-seconds 30 > random-report.json
```

If your checkout does not yet have the lockfile, use the development setup
instructions appropriate to that checkout. Report output is JSON on stdout;
invalid arguments produce a nonzero exit status and a diagnostic on stderr.
Use `--scenario train`, `evaluation` or `debug`. The environment's evaluation
split is preliminary and is not a fixed, validated held-out benchmark.

Episode `i` resets the environment with `seed + 2*i` and seeds its action space
with `seed + 2*i + 1`; both values are included in each record. Seeds must be
nonnegative and fit the resulting unsigned 32-bit range. Each record contains
return, environment termination/truncation flags, outcome, control-step count,
and elapsed simulation time; `outcome_counts` summarizes the episodes. The
runner closes the environment even if sampling or stepping fails. Returns are
reward sums, **not** independent success metrics. Outcomes come from the
environment's current experimental classifier.

Identical seeds are expected to reproduce rollouts on the same software and
hardware configuration, not necessarily across MuJoCo versions or platforms.
Avoid comparing its results to trained policies until the fixed scenario suite
and full evaluation protocol have been implemented and versioned.

Run focused tests with `PYTHONPATH=src python -m pytest -q tests/evaluation`.
