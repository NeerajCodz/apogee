"""Run a seeded random policy in APOGEE's experimental 3D environment."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter

from apogee.envs import RocketLandingEnv

_MAX_SEED = 2**32 - 1


def run_random_rollouts(
    *, seed: int, episodes: int, scenario: str = "evaluation", max_seconds: float = 30.0
) -> dict:
    """Run independent, headless rollouts and return a JSON-serializable report.

    Episode ``i`` uses ``seed + 2*i`` for the environment and the following
    integer for its action space. Both seeds are recorded in the output.
    Reproducibility is limited to the same software/platform/numerical setup.
    """
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes < 1:
        raise ValueError("episodes must be a positive integer")
    if seed + 2 * episodes - 1 > _MAX_SEED:
        raise ValueError("episode seeds must fit within an unsigned 32-bit integer")
    if scenario not in {"train", "evaluation", "debug"}:
        raise ValueError("scenario must be train, evaluation, or debug")
    if isinstance(max_seconds, bool) or not isinstance(max_seconds, int | float):
        raise TypeError("max_seconds must be a positive finite number")
    if not math.isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError("max_seconds must be a positive finite number")

    env = RocketLandingEnv(max_seconds=max_seconds)
    results = []
    try:
        for index in range(episodes):
            env_seed, action_seed = seed + 2 * index, seed + 2 * index + 1
            env.reset(seed=env_seed, options={"scenario": scenario})
            env.action_space.seed(action_seed)
            total_reward = 0.0
            steps = 0
            while True:
                action = env.action_space.sample()
                _, reward, terminated, truncated, info = env.step(action)
                total_reward += float(reward)
                steps += 1
                if not math.isfinite(total_reward):
                    raise RuntimeError("rollout returned non-finite cumulative reward")
                if terminated or truncated:
                    results.append(
                        {
                            "episode": index,
                            "environment_seed": env_seed,
                            "action_seed": action_seed,
                            "steps": steps,
                            "return": total_reward,
                            "terminated": bool(terminated),
                            "truncated": bool(truncated),
                            "outcome": info.get("outcome"),
                            "simulation_time_s": float(info["time"]),
                        }
                    )
                    break
    finally:
        env.close()

    counts = Counter(str(record["outcome"]) for record in results)
    return {
        "schema_version": 1,
        "policy": "uniform_random_action_space",
        "scenario": scenario,
        "base_seed": seed,
        "max_seconds": float(max_seconds),
        "episodes": results,
        "outcome_counts": dict(sorted(counts.items())),
    }


def main(argv: list[str] | None = None) -> int:
    """Print a machine-readable report to stdout; write errors to stderr."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument(
        "--scenario", choices=("train", "evaluation", "debug"), default="evaluation"
    )
    parser.add_argument("--max-seconds", type=float, default=30.0)
    args = parser.parse_args(argv)
    try:
        report = run_random_rollouts(
            seed=args.seed,
            episodes=args.episodes,
            scenario=args.scenario,
            max_seconds=args.max_seconds,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
