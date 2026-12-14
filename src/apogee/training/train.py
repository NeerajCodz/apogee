"""Train a CPU policy in APOGEE and print its unique run directory."""

import argparse
from contextlib import ExitStack
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import gymnasium as gym
import torch
from stable_baselines3 import PPO

import apogee.envs  # noqa: F401 - register the versioned environment
from apogee.configuration import (
    default_config,
    load_config,
    resolve_config,
    save_config,
)
from apogee.training.checkpoint import (
    ENV_ID,
    digest,
    provenance,
    save_checkpoint,
    write_manifest,
)
from apogee.training.metrics import VALIDATION_SEED, Diagnostics
from apogee.training.offpolicy import model_kwargs, off_policy


def _ppo(training):
    # SB3 rounds up to entire rollouts. Choose exact divisors, never overrun.
    def divisor(total, limit):
        for size in range(min(limit, total), 1, -1):
            if total % size == 0:
                return size
        return None

    rollout = divisor(training.total_timesteps, 1024)
    if rollout is None:
        raise ValueError("PPO budget must be divisible by an integer in [2, 1024]")
    batch = divisor(rollout, 64) or rollout
    return PPO, {
        "n_steps": rollout,
        "batch_size": batch,
        "n_epochs": 10,
        "learning_rate": 0.0003,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "policy_kwargs": {"net_arch": [64, 64]},
    }


def train(
    config,
    *,
    output="runs",
    eval_every=0,
    log_dir=None,
    tensorboard=False,
    metrics=True,
):
    """Train a single policy and return its directory. Seeds affect process RNGs."""
    config = resolve_config(asdict(config))
    spec = config.training
    if type(eval_every) is not int or eval_every < 0:
        raise ValueError("eval_every must be a non-negative integer")
    if spec.seed in range(9000, 9036) or spec.seed == VALIDATION_SEED:
        raise ValueError("training seed reserved for held-out or validation scenarios")
    cls, settings = _ppo(spec) if spec.algorithm == "ppo" else off_policy(spec)
    run_id = f"{spec.algorithm}-{spec.seed}-{uuid4().hex}"
    run = Path(output) / run_id
    logs = run if log_dir is None else Path(log_dir) / run_id
    manifest = {
        **provenance(),
        "schema_version": 1,
        "run_id": run_id,
        "started_utc": datetime.now(UTC).isoformat(),
        "environment": ENV_ID,
        "scenario": "train",
        "control_steps": spec.total_timesteps,
        "validation": {
            "scenario": "evaluation",
            "seed": VALIDATION_SEED,
            "every": eval_every,
        },
        "training": asdict(spec),
        "policy": "MlpPolicy",
        "settings": settings,
        "logs": str(logs.resolve()),
        "metrics": metrics,
        "tensorboard": tensorboard,
        "torch_threads": 1,
    }
    with ExitStack() as stack:
        stack.callback(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        env = stack.enter_context(gym.make(ENV_ID, config=config))
        validation = (
            stack.enter_context(gym.make(ENV_ID, config=config)) if eval_every else None
        )
        run.mkdir(parents=True)
        if logs.resolve() != run.resolve():
            logs.mkdir(parents=True)
        save_config(config, run / "config.json")
        manifest["config_sha256"] = digest(run / "config.json")
        write_manifest(run, manifest)
        stream = writer = None
        if metrics:
            stream = stack.enter_context(
                (logs / "metrics.jsonl").open("x", encoding="utf8")
            )
        if tensorboard:
            from torch.utils.tensorboard import SummaryWriter

            writer = stack.enter_context(SummaryWriter(str(logs / "tensorboard")))
        model = cls(
            "MlpPolicy",
            env,
            device=spec.device,
            seed=spec.seed,
            **model_kwargs(settings, env.action_space),
        )
        callback = Diagnostics(validation, eval_every, stream, writer)
        model.learn(spec.total_timesteps, callback=callback, log_interval=None)
        if model.num_timesteps != spec.total_timesteps:
            raise RuntimeError("unexpected interaction budget")
        manifest.update(
            callback.timing(),
            episodes=callback.episodes,
            last_validation=callback.last_validation,
        )
    save_checkpoint(run, model, manifest)
    return run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--algorithm", choices=["ppo", "sac", "td3"])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument(
        "--eval-every",
        type=int,
        default=0,
        help="validation interval in interactions (0 disables)",
    )
    parser.add_argument("--log-dir", type=Path, help="parent for per-run logs")
    parser.add_argument("--tensorboard", action="store_true")
    parser.add_argument(
        "--no-metrics", action="store_true", help="disable JSONL logging"
    )
    args = parser.parse_args(argv)
    overrides = {
        f"training.{key}": value
        for key, value in {
            "algorithm": args.algorithm,
            "seed": args.seed,
            "total_timesteps": args.steps,
        }.items()
        if value is not None
    }
    try:
        config = (
            load_config(args.config, overrides)
            if args.config
            else resolve_config(asdict(default_config()), overrides)
        )
        run = train(
            config,
            output=args.output,
            eval_every=args.eval_every,
            log_dir=args.log_dir,
            tensorboard=args.tensorboard,
            metrics=not args.no_metrics,
        )
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    print(run)


if __name__ == "__main__":
    main()
