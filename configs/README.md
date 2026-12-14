# Configurations

[default.json](default.json) supplies schema v1 settings for simulation,
task thresholds, reward weights and CPU training. The [configuration guide](../docs/configuration.md)
describes validation, overrides and saving resolved settings.

Use the same task settings for [training](../src/apogee/training/README.md)
and [evaluation](../src/apogee/evaluation/benchmark.md). Save run-specific
files under `runs/`. Keep the [held-out grid](../src/apogee/evaluation/suite.md)
separate from training and tuning.
