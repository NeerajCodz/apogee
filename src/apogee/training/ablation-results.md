# PPO reward study on the fixed v1 grid

**None of the four reward settings produced a landing** in 4,608 held-out
episodes. With the progress term, more final episodes reached the time
limit and fewer left the allowed region. That change in failure mode
did not improve the measured success rate.

All 32 runs completed on December 14, 2026. Each used 131,072 training
interactions, totaling 4,194,304. The four evaluation checkpoints per run
each used the same 36 starts. No policies, seeds or episodes were dropped.
Across all checkpoints, 3,097 episodes left the allowed region, 960 timed
out and 551 ended in crashes.

## Learning curves and failure modes

The mean landing rate and between-seed sample standard deviation were both
zero at **every** checkpoint in every arm. Each cell below covers 288
evaluations across eight seeds. Counts are **crashes / out of bounds /
timeouts**, grouped by training interactions per policy.

| Reward | 32,768 | 65,536 | 98,304 | 131,072 | CPU seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sparse | 26 / 262 / 0 | 55 / 233 / 0 | 30 / 197 / 61 | 12 / 167 / 109 | 1,042.19 |
| Progress | 67 / 221 / 0 | 122 / 153 / 13 | 19 / 125 / 144 | 0 / 81 / 207 | 1,089.61 |
| Speed | 51 / 237 / 0 | 46 / 242 / 0 | 33 / 186 / 69 | 25 / 118 / 145 | 1,054.55 |
| Tilt | 34 / 254 / 0 | 30 / 256 / 2 | 1 / 229 / 58 | 0 / 136 / 152 | 1,067.63 |

For seeds 11, 23, 37, 53, 71, 89, 107 and 131, the final paired
difference in landing rate was **0 percentage points for every seed**
for progress minus sparse, speed minus sparse and tilt minus sparse.
All three mean differences were zero. None of the hypothesized improvements
was observed at this budget.

The independent unit is a training seed. With eight seed-level rates per
arm, the protocol's pointwise 95% Hoeffding interval for each mean was
0% to 48.02% after clipping. The interval is deliberately conservative.
These results cannot establish equivalence or predict performance on other
starts. More timeouts can reflect avoiding terminal penalties, so learning
curves based on return alone would obscure the failures.

Worker CPU time across training, reloads and evaluation totaled 4,253.99
seconds. Parallel execution took 1,118.64 seconds of elapsed time including
worker startup and aggregation.

## How to repeat the run

Use a clean checkout with Python 3.12 and the [locked dependencies](../../../docs/development.md).
The [original v1 protocol](../../../docs/reward-ablations.md) records the
pre-run plan. It describes the state before this experiment.

```sh
uv sync --locked --extra sim --extra train --extra dev
. .venv/bin/activate
unset DISPLAY
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# Recompute the tables from the published data without training.
python -m apogee.training.study_results src/apogee/training/evidence-v1.json

# Run the full experiment again in a fresh directory.
python -m apogee.training.ablation runs/study --workers 4
python -m apogee.training.study_results runs/study
```

The [evidence](evidence-v1.json) includes the suite, per-run configurations,
costs, checkpoint hashes and all case outcomes in manifest order. Each arm
uses the same eight training seeds. Within each seed the initialization and
episode-indexed PCG64 draws are matched across arms. The runner rejects exact
held-out starts. This experiment uses a 20-second time limit and the v1
study bounds, which differ from the general baseline command. Its evaluation
loads the four post-update policies and uses deterministic actions.

The runner writes the plan and protocol before training. It saves each
checkpoint archive, raw evaluation records, first-contact metrics, commands
and model digest locally. The compact evidence omits the large archives and
full traces. Only load checkpoint files you produced or otherwise trust.
A failed run retains its failure reason in `observations.json`. Inspect
`curves.json` for missing-data bounds. Publishing the complete summary
requires every arm, seed and checkpoint. The output directory must be new.

## Source and checks

The host used Linux x86-64 on AMD EPYC 9V45, Python 3.12.16, torch 2.15.0+cpu,
Stable-Baselines3 2.9.2, MuJoCo 4.1.0, Gymnasium 1.4.0 and NumPy 2.5.5.
Four parallel CPU workers each used one Torch thread. Timing is host-specific.
The study ran from a frozen source export during integration, before a merged
revision was available. Its revision field is null. File hashes identify
the exact inputs, including the runner, scene, environment, reward function,
scenario grid, lockfile and plan. The source archive SHA-256 was
`527c7316320d9614d85bf543e4cf2df9bdc7b3c89d91b30ac2b75620f8f6bf94`.
The generated plan SHA-256 was
`e04bdd473d66e2c2c7baaa826dec9204879945ad65b0869c830e7636debeddeb`.
During integration, edits to the general training CLI, the general checkpoint
loader and the top-level benchmark report changed their source digests. The
study builds PPO directly and uses the same per-case rollout function. The
frozen environment, rewards, scenario grid and study runner were unchanged.

The evidence check compared each policy digest, case ID and success flag
to the saved run data. A fresh process also reloaded all four final policies
for seed 11 and repeated cases 9000, 9017 and 9035. Actions matched at
relative tolerance 1e-6 and episode metrics matched on this host.
Independent checks covered 844,671 recorded actions, all 4,608 initial
decisions across 128 reloaded archives and 32 complete trajectory replays.
`python -m pytest -q tests/training/test_ablation.py` checks matched
resets, arm definitions and a reduced run with evidence integrity checks.
