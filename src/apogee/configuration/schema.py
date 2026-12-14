"""Experiment configuration; loading and overriding never executes simulation code."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    """Invalid configuration, with the offending field in the message."""


@dataclass(frozen=True)
class Simulation:
    physics_dt_s: float
    control_substeps: int


@dataclass(frozen=True)
class Task:
    max_episode_steps: int
    landing_radius_m: float
    max_horizontal_speed_m_s: float
    max_vertical_speed_m_s: float
    max_landing_tilt_rad: float
    max_angular_speed_rad_s: float
    stable_contact_s: float


@dataclass(frozen=True)
class Reward:
    progress: float
    speed: float
    tilt: float
    angular_speed: float
    control_effort: float
    fuel: float
    time: float
    success: float
    crash: float
    out_of_bounds: float
    timeout: float


@dataclass(frozen=True)
class Training:
    algorithm: str
    device: str
    seed: int
    total_timesteps: int


@dataclass(frozen=True)
class Config:
    schema_version: int
    simulation: Simulation
    task: Task
    reward: Reward
    training: Training


def _object(value: Any, cls: type, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{path} must be an object")
    expected = {field.name for field in fields(cls)}
    actual = set(value)
    if actual != expected:
        missing, unknown = expected - actual, actual - expected
        raise ConfigError(
            f"{path}: missing={sorted(missing)}, unknown={sorted(unknown, key=str)}"
        )
    return value


def _number(
    value: Any, path: str, *, positive: bool = False, nonnegative: bool = False
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{path} must be a number")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ConfigError(f"{path} must be finite") from exc
    if not math.isfinite(value):
        raise ConfigError(f"{path} must be finite")
    if positive and value <= 0:
        raise ConfigError(f"{path} must be greater than zero")
    if nonnegative and value < 0:
        raise ConfigError(f"{path} must be non-negative")
    return value


def _integer(value: Any, path: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ConfigError(f"{path} must be an integer >= {minimum}")
    try:
        json.dumps(value)  # Python overrides bypass the JSON decoder's digit limit.
    except ValueError as exc:
        raise ConfigError(f"{path} exceeds the JSON integer limit") from exc
    return value


def resolve_config(
    raw: Mapping[str, Any], overrides: Mapping[str, Any] | None = None
) -> Config:
    """Validate a complete config, applying dotted-field overrides last.

    Both the base and overrides have to be valid: overrides cannot conceal a
    missing, misspelled or otherwise invalid base field. This catches stale
    experiment files before a run begins. Neither input is modified.
    """
    base = _parse(raw)
    data = asdict(base)
    if overrides is not None:
        if not isinstance(overrides, Mapping):
            raise ConfigError("overrides must be a mapping of dotted field names")
        for key, value in overrides.items():
            if not isinstance(key, str):
                raise ConfigError("override keys must be strings")
            parts = key.split(".")
            if (
                len(parts) != 2
                or parts[0] not in data
                or not isinstance(data[parts[0]], dict)
            ):
                raise ConfigError(f"unknown override: {key}")
            if parts[1] not in data[parts[0]]:
                raise ConfigError(f"unknown override: {key}")
            data[parts[0]][parts[1]] = value
    return _parse(data)


def _parse(raw: Mapping[str, Any]) -> Config:
    root = _object(raw, Config, "config")
    if type(root["schema_version"]) is not int or root["schema_version"] != 1:
        raise ConfigError("config.schema_version must be the integer 1")
    sim = _object(root["simulation"], Simulation, "simulation")
    task = _object(root["task"], Task, "task")
    reward = _object(root["reward"], Reward, "reward")
    train = _object(root["training"], Training, "training")
    simulation = Simulation(
        _number(sim["physics_dt_s"], "simulation.physics_dt_s", positive=True),
        _integer(sim["control_substeps"], "simulation.control_substeps", minimum=1),
    )
    try:
        control_dt = simulation.physics_dt_s * simulation.control_substeps
    except OverflowError as exc:
        raise ConfigError("simulation control interval must be finite") from exc
    if not math.isfinite(control_dt):
        raise ConfigError("simulation control interval must be finite")
    tilt = _number(
        task["max_landing_tilt_rad"], "task.max_landing_tilt_rad", nonnegative=True
    )
    if tilt > math.pi:
        raise ConfigError("task.max_landing_tilt_rad must be <= pi")
    task_config = Task(
        _integer(task["max_episode_steps"], "task.max_episode_steps", minimum=1),
        _number(task["landing_radius_m"], "task.landing_radius_m", positive=True),
        _number(
            task["max_horizontal_speed_m_s"],
            "task.max_horizontal_speed_m_s",
            nonnegative=True,
        ),
        _number(
            task["max_vertical_speed_m_s"],
            "task.max_vertical_speed_m_s",
            nonnegative=True,
        ),
        tilt,
        _number(
            task["max_angular_speed_rad_s"],
            "task.max_angular_speed_rad_s",
            nonnegative=True,
        ),
        _number(task["stable_contact_s"], "task.stable_contact_s", positive=True),
    )
    reward_config = Reward(
        *(
            _number(reward[field.name], f"reward.{field.name}", nonnegative=True)
            for field in fields(Reward)
        )
    )
    if not isinstance(train["algorithm"], str) or train["algorithm"] not in (
        "ppo",
        "sac",
        "td3",
    ):
        raise ConfigError("training.algorithm must be one of ppo, sac, td3")
    if not isinstance(train["device"], str) or train["device"] != "cpu":
        raise ConfigError("training.device must be cpu in schema v1")
    training = Training(
        train["algorithm"],
        train["device"],
        _integer(train["seed"], "training.seed", minimum=0),
        _integer(train["total_timesteps"], "training.total_timesteps", minimum=1),
    )
    if training.seed >= 2**32:
        raise ConfigError("training.seed must be less than 2**32")
    return Config(1, simulation, task_config, reward_config, training)


def default_config() -> Config:
    """Return baseline example values, not validated physical performance."""
    return resolve_config(
        {
            "schema_version": 1,
            "simulation": {"physics_dt_s": 0.01, "control_substeps": 5},
            "task": {
                "max_episode_steps": 1000,
                "landing_radius_m": 1.0,
                "max_horizontal_speed_m_s": 0.5,
                "max_vertical_speed_m_s": 0.5,
                "max_landing_tilt_rad": math.pi / 18,
                "max_angular_speed_rad_s": 0.2,
                "stable_contact_s": 0.25,
            },
            "reward": {
                "progress": 1.0,
                "speed": 0.05,
                "tilt": 0.1,
                "angular_speed": 0.02,
                "control_effort": 0.01,
                "fuel": 0.0,
                "time": 0.01,
                "success": 100.0,
                "crash": 100.0,
                "out_of_bounds": 100.0,
                "timeout": 10.0,
            },
            "training": {
                "algorithm": "ppo",
                "device": "cpu",
                "seed": 42,
                "total_timesteps": 100_000,
            },
        }
    )


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ConfigError(f"duplicate field: {key}")
        result[key] = value
    return result


def load_config(path: str | Path, overrides: Mapping[str, Any] | None = None) -> Config:
    try:
        with Path(path).open(encoding="utf-8") as stream:
            data = json.load(stream, object_pairs_hook=_unique_object)
    except (OSError, ValueError) as exc:
        raise ConfigError(f"cannot load configuration {path}: {exc}") from exc
    return resolve_config(data, overrides)


def save_config(config: Config, path: str | Path) -> None:
    """Validate and write the resolved configuration as UTF-8 JSON."""
    data = asdict(config)
    resolved = asdict(resolve_config(data))
    if resolved != data:
        raise ConfigError("configuration would lose precision during serialization")
    Path(path).write_text(
        json.dumps(resolved, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
