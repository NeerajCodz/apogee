"""Score a random, controller or trusted local SB3 policy on the fixed v1 grid."""

import argparse
import json
import math
import random
import time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import gymnasium as gym
import numpy as np

import apogee.envs  # noqa: F401 - register the v0 task
from apogee.configuration import default_config, load_config, resolve_config
from apogee.evaluation.metrics import effort, episode_metrics, summarize
from apogee.evaluation.scenarios import HELD_OUT_SEEDS, SUITE, SUITE_ID

ENV_ID = "Apogee/RocketLanding-v0"
SUITE_SIZE = len(SUITE)


def _policy(policy, run_dir, config):
    """Return a decision function, its episode reset, policy identity and config."""
    if policy == "checkpoint":
        if run_dir is None or config is not None:
            raise ValueError("checkpoint requires --run-dir and uses its own config")
        # Loading an SB3 policy also sets global seeds. Restore the caller's
        # streams on success and failure. Evaluation itself uses local RNGs.
        python_state, numpy_state = random.getstate(), np.random.get_state()
        try:
            import torch

            with torch.random.fork_rng(devices=[]):
                from apogee.training.checkpoint import digest, load_checkpoint

                model, config = load_checkpoint(run_dir)
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
        if config.training.seed in HELD_OUT_SEEDS:
            raise ValueError("training used a reserved evaluation seed")
        identity = {
            "name": config.training.algorithm,
            "sha256": digest(Path(run_dir) / "final.zip"),
            "training_seed": config.training.seed,
            "steps": model.num_timesteps,
        }
        return (
            lambda obs: model.predict(obs, deterministic=True)[0],
            None,
            identity,
            config,
        )

    if run_dir is not None:
        raise ValueError("--run-dir requires --policy checkpoint")
    config = default_config() if config is None else resolve_config(asdict(config))
    if policy == "random":
        return None, None, {"name": "uniform-random-v1", "training_seed": None}, config
    if policy == "controller":
        from apogee.evaluation.pid import PIDController

        sim = config.simulation
        pid = PIDController(dt_s=sim.physics_dt_s * sim.control_substeps)
        identity = {
            "name": "pid-descent-v1",
            "training_seed": None,
            "gains": asdict(pid.gains),
            "dt_s": pid.dt_s,
            "hover_height_m": pid.hover_height_m,
        }
        return pid, pid.reset, identity, config
    raise ValueError("unknown policy")


def rollout(env, case, decide, max_steps):
    """Reset one held-out case and evaluate decide(obs) -> action, or None for random."""
    velocity = (0.0, 0.0, case.vz_m_s)
    obs, _ = env.reset(
        seed=case.reset_seed,
        options={
            "scenario": "evaluation",
            "position": case.position_m,
            "velocity": velocity,
        },
    )
    if tuple(obs) != (*case.position_m, *velocity, 1, 0, 0, 0, 0, 0, 0):
        raise RuntimeError(f"unexpected start for {case.episode_id}")
    action_seed = None
    if decide is None:
        action_seed = case.reset_seed + 81000
        env.action_space.seed(action_seed)
    duration = cost = total_return = 0.0
    for step in range(1, max_steps + 1):
        action = env.action_space.sample() if decide is None else decide(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        cost += effort(action, info["time"] - duration)
        duration = info["time"]
        total_return += float(reward)
        if not math.isfinite(total_return):
            raise RuntimeError("non-finite return")
        if terminated or truncated:
            outcome = info["outcome"]
            if terminated == truncated or truncated != (outcome == "timeout"):
                raise RuntimeError("inconsistent episode flags")
            return {
                "id": case.episode_id,
                "band": case.band,
                "reset_seed": case.reset_seed,
                "action_seed": action_seed,
                "steps": step,
                "return": total_return,
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                **episode_metrics(
                    outcome=outcome,
                    duration_s=duration,
                    effort_s=cost,
                    terminal=obs,
                    first_contact=info["first_contact"],
                ),
            }
    raise RuntimeError("episode exceeded configured budget")


def evaluate(policy="random", *, run_dir=None, episodes=SUITE_SIZE, config=None):
    """Return a JSON-compatible report. A shorter prefix is a smoke test only."""
    if type(episodes) is not int or not 1 <= episodes <= SUITE_SIZE:
        raise ValueError(f"episodes must be an integer in [1, {SUITE_SIZE}]")
    decide, reset, identity, config = _policy(policy, run_dir, config)
    records = []
    with gym.make(ENV_ID, config=config) as env:
        xy_limit, min_z, max_z = env.unwrapped.bounds
        start = time.perf_counter()
        for case in SUITE[:episodes]:
            if reset is not None:
                reset()
            records.append(rollout(env, case, decide, config.task.max_episode_steps))
        wall_time_s = time.perf_counter() - start
    settings = asdict(config)
    if policy != "checkpoint":
        del settings["training"]  # no training took place for these policies
    return {
        "schema_version": 1,
        "suite_id": SUITE_ID,
        "complete_suite": episodes == SUITE_SIZE,
        "environment": ENV_ID,
        "config": settings,
        "bounds_m": {"abs_xy": xy_limit, "min_z": min_z, "max_z": max_z},
        "packages": {p: version(p) for p in ("mujoco", "gymnasium", "numpy")},
        "policy": identity,
        "episodes": records,
        "summary": summarize(records),
        "success": {r["id"]: r["outcome"] == "landed" for r in records},
        "rollout_wall_time_s": wall_time_s,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--policy", choices=("random", "controller", "checkpoint"), default="random"
    )
    parser.add_argument("--episodes", type=int, default=SUITE_SIZE)
    parser.add_argument("--run-dir", type=Path, help="trusted local training run")
    parser.add_argument(
        "--config", type=Path, help="task config for random or controller"
    )
    parser.add_argument("--output", type=Path, help="new JSON file (default stdout)")
    args = parser.parse_args(argv)
    try:
        report = evaluate(
            args.policy,
            run_dir=args.run_dir,
            episodes=args.episodes,
            config=load_config(args.config) if args.config is not None else None,
        )
        result = json.dumps(report, indent=2, allow_nan=False)
        if args.output is None:
            print(result)
        else:
            with args.output.open("x", encoding="utf-8") as stream:
                print(result, file=stream)
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
