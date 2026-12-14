# Compare policies on fixed starts

Install the locked simulation, training and test dependencies in Python 3.12.
From the project root, run these commands in the activated environment.

```sh
uv sync --locked --extra sim --extra train --extra dev
. .venv/bin/activate
python -m apogee.evaluation.scenarios > grid.json
python -m apogee.evaluation.benchmark --policy random --output random.json
python -m apogee.evaluation.benchmark --policy controller --output pid.json
run=$(python -m apogee.training.train --algorithm ppo --seed 42 --steps 64)
python -m apogee.evaluation.benchmark --policy checkpoint --run-dir "$run" --output ppo.json
```

The 64-step command tests the pipeline. It cannot establish policy quality.
Load **only trusted local training runs**. The loader checks configuration
and archive digests for corruption. A digest does not establish provenance.
The report includes the archive SHA-256, algorithm, training seed and budget.
Saved policies use deterministic CPU prediction and their own run config.
For comparable baselines, use the same environment and reward settings via
`--config "$run/config.json"`. With no config, baselines use schema defaults.
Random and controller reports omit unused training settings.

## Protocol

Each invocation creates a fresh, headless Gymnasium environment. Each episode
resets it with the explicit start and seed from the [v1 grid](suite.md).
Checkpoint loading restores the caller's global Python, NumPy and CPU Torch
random streams. Use separate processes when training concurrently.
Random actions use separate action-space seeds 90000–90035. The controller
resets its internal history before each start. A shorter prefix using
`--episodes N` (1–36) is for smoke tests. Only 36 sets `complete_suite` to
true. Do not select policies or tune parameters on this held-out set.

The JSON v1 report includes suite, environment, resolved settings, world
bounds, package versions, policy identity and per-episode records. Match
`episodes[].id` to the manifest. Compare `summary.rates.landed` alongside
crash, out-of-bounds and timeout rates. Inspect first-contact versus terminal
metrics and sample variation as [defined here](suite.md). Return is diagnostic
only. The `success` mapping can populate a checkpoint in a
[learning curve plan](../../../docs/evaluation-curves.md) for complete runs.
Elapsed wall time covers resets, decisions, simulation and measurement. It
excludes loading, serialization and setup, and varies with the host.

Omit `--output` to print JSON to stdout. File output needs an existing parent
directory and a new filename. Invalid counts, inconsistent flags, failed
loads and unavailable policy dependencies cause a nonzero exit. Do not
treat missing runs as failed landings. Archive the invocation, code revision,
grid, config and run directory with reports. Repeated results are comparable
on a fixed software and hardware stack within floating-point tolerances.
Run `python -m pytest -q tests/evaluation/test_benchmark.py` for the CLI and
integration checks.
