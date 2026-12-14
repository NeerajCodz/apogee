"""Compute individual reward terms without owning simulation or episode state.

The caller owns terminal classification and must call this exactly once per
transition. Position is pad-relative; linear and angular velocities are in the
world frame. The tilt angle is the angle between the body +Z and world +Z axes.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from enum import Enum
from math import isfinite, pi, sqrt

Vector3 = tuple[float, float, float]
Action = tuple[float, float, float, float]


def _vector(name: str, values: tuple[float, ...], length: int) -> tuple[float, ...]:
    try:
        result = tuple(float(value) for value in values)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain {length} finite numbers") from exc
    if len(result) != length or not all(isfinite(value) for value in result):
        raise ValueError(f"{name} must contain {length} finite numbers")
    return result


def _finite(name: str, value: float) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _norm(v: tuple[float, ...]) -> float:
    return sqrt(sum(x * x for x in v))


class LandingOutcome(str, Enum):
    """Episode outcome is supplied by the environment, never inferred here."""

    SUCCESS = "success"
    CRASH = "crash"
    OUT_OF_BOUNDS = "out_of_bounds"
    TIMEOUT = "timeout"


@dataclass(frozen=True)
class LandingState:
    """One state in SI units: metres, metres/s, radians and radians/s."""

    position_m: Vector3
    velocity_mps: Vector3
    tilt_rad: float
    angular_velocity_radps: Vector3

    def __post_init__(self) -> None:
        for name in ("position_m", "velocity_mps", "angular_velocity_radps"):
            object.__setattr__(self, name, _vector(name, getattr(self, name), 3))
        tilt = _finite("tilt_rad", self.tilt_rad)
        if not 0.0 <= tilt <= pi:
            raise ValueError("tilt_rad must be between 0 and pi radians")
        object.__setattr__(self, "tilt_rad", tilt)


@dataclass(frozen=True)
class RewardConfig:
    """Nonnegative weights; scales are fixed and documented in the README."""

    progress: float = 1.0
    speed: float = 0.05
    tilt: float = 0.1
    angular_speed: float = 0.02
    control_effort: float = 0.01
    fuel: float = 0.0
    time: float = 0.01
    success: float = 100.0
    crash: float = 100.0
    out_of_bounds: float = 100.0
    timeout: float = 10.0

    def __post_init__(self) -> None:
        for field in fields(self):
            value = _finite(field.name, getattr(self, field.name))
            if value < 0:
                raise ValueError(f"{field.name} weight must be nonnegative")
            object.__setattr__(self, field.name, value)


@dataclass(frozen=True)
class RewardTransition:
    previous: LandingState
    current: LandingState
    action: Action
    dt_s: float
    outcome: LandingOutcome | None = None
    fuel_consumed_kg: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.previous, LandingState) or not isinstance(
            self.current, LandingState
        ):
            raise TypeError("previous and current must be LandingState values")
        action = _vector("action", self.action, 4)
        if any(abs(value) > 1 for value in action):
            raise ValueError("action values must be in [-1, 1]")
        object.__setattr__(self, "action", action)
        dt = _finite("dt_s", self.dt_s)
        if dt <= 0:
            raise ValueError("dt_s must be positive")
        object.__setattr__(self, "dt_s", dt)
        if self.outcome is not None and not isinstance(self.outcome, LandingOutcome):
            raise ValueError("outcome must be a LandingOutcome or None")
        if self.fuel_consumed_kg is not None:
            fuel = _finite("fuel_consumed_kg", self.fuel_consumed_kg)
            if fuel < 0:
                raise ValueError("fuel_consumed_kg must be nonnegative")
            object.__setattr__(self, "fuel_consumed_kg", fuel)


@dataclass(frozen=True)
class RewardResult:
    total: float
    raw: Mapping[str, float]
    weighted: Mapping[str, float]
    fuel_observed: bool
    outcome: LandingOutcome | None


def compute_reward(
    transition: RewardTransition, config: RewardConfig | None = None
) -> RewardResult:
    """Return signed raw and weighted terms plus total for a single transition.

    The environment must not call this again after an episode has ended: a
    terminal outcome is a one-transition event, not persistent state. Actual
    fuel use is optional and distinct from the control-effort proxy.
    """
    if not isinstance(transition, RewardTransition):
        raise TypeError("transition must be a RewardTransition")
    config = config if config is not None else RewardConfig()
    if not isinstance(config, RewardConfig):
        raise TypeError("config must be a RewardConfig")
    if config.fuel and transition.fuel_consumed_kg is None:
        raise ValueError("fuel_consumed_kg is required when the fuel weight is nonzero")

    prev = transition.previous
    cur = transition.current
    dt = transition.dt_s
    throttle = (transition.action[0] + 1.0) / 2.0
    torque = transition.action[1:]
    # Progress is a distance difference; all rate penalties are integrated over dt.
    raw = {
        "progress": _norm(prev.position_m) - _norm(cur.position_m),
        "speed": -_norm(cur.velocity_mps) * dt,
        "tilt": -cur.tilt_rad * dt,
        "angular_speed": -_norm(cur.angular_velocity_radps) * dt,
        "control_effort": -(throttle * throttle + sum(x * x for x in torque)) * dt,
        "fuel": -(transition.fuel_consumed_kg or 0.0),
        "time": -dt,
        "success": float(transition.outcome == LandingOutcome.SUCCESS),
        "crash": -float(transition.outcome == LandingOutcome.CRASH),
        "out_of_bounds": -float(transition.outcome == LandingOutcome.OUT_OF_BOUNDS),
        "timeout": -float(transition.outcome == LandingOutcome.TIMEOUT),
    }
    weighted = {key: value * getattr(config, key) for key, value in raw.items()}
    total = sum(weighted.values())
    if not all(isfinite(value) for value in (*raw.values(), *weighted.values(), total)):
        raise ValueError("reward calculation produced a non-finite value")
    return RewardResult(
        total,
        raw,
        weighted,
        transition.fuel_consumed_kg is not None,
        transition.outcome,
    )
