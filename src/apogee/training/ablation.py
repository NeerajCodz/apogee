"""Execute the fixed v1 reward comparison from docs/reward-ablations.md."""

import argparse
import json
import multiprocessing
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import product
from pathlib import Path
from time import perf_counter, process_time

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from apogee.configuration import default_config, resolve_config, save_config
from apogee.evaluation.benchmark import rollout
from apogee.evaluation.curves import summarize
from apogee.evaluation.scenarios import SUITE, manifest
from apogee.training.checkpoint import ENV_ID, digest, provenance

SEEDS = (11, 23, 37, 53, 71, 89, 107, 131)
STEPS = (32768, 65536, 98304, 131072)
ARMS = {
    "sparse": {},
    "progress": {"progress": 1},
    "speed": {"speed": 0.05},
    "tilt": {"tilt": 0.1},
}
PPO_SETTINGS = {
    "n_steps": 1024,
    "batch_size": 64,
    "n_epochs": 10,
    "learning_rate": 0.0003,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "policy_kwargs": {"net_arch": [64, 64]},
}
BOUNDS = (10, 0, 10)
EXCLUDED = frozenset((*s.position_m, s.vz_m_s) for s in SUITE)


def settings(arm, seed):
    data = asdict(default_config())
    data["training"].update(seed=seed, total_timesteps=STEPS[-1])
    data["task"]["max_episode_steps"] = 400
    data["reward"] = dict.fromkeys(data["reward"], 0.0)
    data["reward"].update(
        success=100, crash=100, out_of_bounds=100, timeout=10, **ARMS[arm]
    )
    return resolve_config(data)


class MatchedStarts(gym.Wrapper):
    """Independent starts matched by training seed and episode index across arms."""

    def __init__(self, env, seed):
        super().__init__(env)
        self.starts = np.random.Generator(np.random.PCG64(seed))

    def reset(self, *, seed=None, options=None):
        while True:
            start = self.starts.uniform((-1.5, -1.5, 2.5, -1), (1.5, 1.5, 4.5, 0))
            if tuple(start) not in EXCLUDED:
                return self.env.reset(
                    seed=seed,
                    options={
                        "position": start[:3],
                        "velocity": (0, 0, start[3]),
                    },
                )


class Snapshots(BaseCallback):
    """Save only after the gradient updates at the four predeclared budgets."""

    def __init__(self, folder):
        super().__init__()
        self.folder = folder

    def _on_step(self):
        return True

    def _on_rollout_start(self):
        if self.num_timesteps in STEPS:
            if not all(
                torch.isfinite(p).all().item() for p in self.model.policy.parameters()
            ):
                raise ValueError("non-finite policy parameters")
            with (self.folder / f"{self.num_timesteps}.zip").open("xb") as stream:
                self.model.save(stream)

    def _on_training_end(self):
        self._on_rollout_start()


def _write(path, data):
    with path.open("x", encoding="utf-8") as stream:
        print(json.dumps(data, allow_nan=False, indent=2), file=stream)


def _evaluate(folder, config, step):
    path = folder / f"{step}.zip"
    policy = PPO.load(path, device="cpu")
    if policy.num_timesteps != step:
        raise ValueError("wrong evaluation budget")
    episodes = []
    with gym.make(ENV_ID, config=config, bounds=BOUNDS) as env:
        for case in SUITE:
            actions = []

            def decide(obs, actions=actions):
                action = policy.predict(obs, deterministic=True)[0]
                actions.append(action.tolist())
                return action

            row = rollout(env, case, decide, config.task.max_episode_steps)
            episodes.append({**row, "actions": actions})
    _write(folder / f"{step}.json", {"sha256": digest(path), "episodes": episodes})
    return {
        "step": step,
        "success": {r["id"]: r["outcome"] == "landed" for r in episodes},
    }


def _run(output, arm, seed):
    torch.set_num_threads(1)
    start, cpu = perf_counter(), process_time()
    folder = output / f"{arm}-{seed}"
    folder.mkdir()
    result = {"method": arm, "seed": seed, "checkpoints": []}
    try:
        config = settings(arm, seed)
        save_config(config, folder / "config.json")
        with gym.make(ENV_ID, config=config, bounds=BOUNDS) as env:
            model = PPO(
                "MlpPolicy",
                MatchedStarts(env, seed),
                device="cpu",
                seed=seed,
                **PPO_SETTINGS,
            )
            model.learn(STEPS[-1], callback=Snapshots(folder))
        for step in STEPS:
            result["checkpoints"].append(_evaluate(folder, config, step))
    except Exception as exc:  # noqa: BLE001 - retain every planned failure
        result["failure"] = f"{type(exc).__name__}: {exc}"
    cost = {"wall_s": perf_counter() - start, "cpu_s": process_time() - cpu}
    _write(folder / "result.json", result)
    _write(folder / "cost.json", cost)
    print(arm, seed, cost, result.get("failure", "complete"), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    output = args.output
    output.mkdir(parents=True)
    plan = {
        "methods": list(ARMS),
        "seeds": list(SEEDS),
        "steps": list(STEPS),
        "episodes": [s.episode_id for s in SUITE],
        "runs": [
            {"method": arm, "seed": seed, "checkpoints": []}
            for seed, arm in product(SEEDS, ARMS)
        ],
    }
    _write(output / "plan.json", plan)
    sources = [
        root / "docs/reward-ablations.md",
        root / "src/apogee/assets/rocket_landing.xml",
        *sorted((root / "src/apogee").rglob("*.py")),
    ]
    _write(
        output / "protocol.json",
        {
            **provenance(),
            "cpu": platform.processor() or platform.machine(),
            "workers": args.workers,
            "torch_threads_per_worker": 1,
            "command": sys.argv,
            "bounds": BOUNDS,
            "ppo": PPO_SETTINGS,
            "source_sha256": {
                str(path.relative_to(root)): digest(path) for path in sources
            },
            "suite": manifest(),
        },
    )
    start = perf_counter()
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = [
            pool.submit(_run, output, run["method"], run["seed"])
            for run in plan["runs"]
        ]
        plan["runs"] = [future.result() for future in futures]
    _write(output / "observations.json", plan)
    _write(output / "curves.json", summarize(plan))
    print("Elapsed seconds", perf_counter() - start)
    if any("failure" in run for run in plan["runs"]):
        raise SystemExit("Study incomplete, inspect observations.json")


if __name__ == "__main__":
    main()
