# CPU SAC and TD3

Use the [same training CLI, v1 config and trusted local checkpoint
loader](README.md) for PPO, SAC and TD3. Keep the comparison budget, seed,
environment and [held-out starts](../evaluation/suite.md) fixed. This shell
loop creates independent directories, saves one final policy per algorithm
and evaluates each on all 36 scenarios.

```sh
. .venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for algorithm in ppo sac td3
do
    run=$(python -m apogee.training.train --config configs/default.json \
        --algorithm "$algorithm" --seed 42 --steps 256 --eval-every 128) || exit 1
    python -m apogee.evaluation.benchmark --policy checkpoint \
        --run-dir "$run" --output "$run/held-out.json" || exit 1
done
```

## Settings

SAC and TD3 use one 50,000-transition replay buffer each, 16 warm-up
interactions with uniform base actions, then one gradient step per interaction
on batches of 16. They use MLPs with two 64-unit hidden layers, discount 0.99
and target smoothing coefficient 0.005. Choose at least 18 interactions so
both algorithms can update the actor. SAC uses its stochastic policy,
automatic entropy tuning and a learning rate of 0.0003. TD3 uses a learning
rate of 0.001, independent zero-mean Gaussian action noise with standard
deviation 0.1 in each normalized axis, policy delay 2 and target policy noise
0.2 clipped at ±0.5. SB3 adds TD3 noise during warm-up too. Validation and
held-out evaluation use deterministic actions without exploration noise.
The run manifest records the resolved settings. Replay history is excluded
from inference checkpoints.

## Smoke measurements

The commands above use the same parameters as a headless Linux x86-64
smoke run on an AMD EPYC 9V45, Python 3.12.16, one Torch thread,
torch 2.15.0+cpu, SB3 2.9.2 and MuJoCo 4.1.0. Learning seconds include
monitoring. Peak resident memory is Linux `ru_maxrss` before held-out
evaluation, measured in a fresh Python process per algorithm.

| Method | Training interactions | Learning seconds | Peak KiB | Held-out outcomes |
| --- | ---: | ---: | ---: | --- |
| PPO | 256 | 0.38 | 356024 | 36 crashes |
| SAC | 256 | 0.78 | 355600 | 36 crashes |
| TD3 | 256 | 1.10 | 353572 | 36 out of bounds |

No run landed. This checks data flow and resource use at one short budget.
Longer off-policy runs fill more of the buffer and can use more resident memory.
The host was shared. Neither a speed ranking nor a performance comparison can
be inferred from single-seed measurements. Record independent training seeds
and spread for a study. Check `tests/training/test_offpolicy.py` for the
automated train, reload, validation and fixed-suite regression checks.

## Longer PPO check

On the same host the [100,000-interaction PPO command](README.md#baseline-command)
completed 1,266 training episodes. Learning including ten monitoring episodes
took 98.26 seconds. Total elapsed time with imports and final save was
100.23 seconds, with peak resident memory of 356,592 KiB. After reloading,
the final checkpoint on the 36 fixed starts yielded 33 out-of-bounds outcomes,
three timeouts and no touchdowns. This separate single-seed run has a
different budget from the three smoke runs.
