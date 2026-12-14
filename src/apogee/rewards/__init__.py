"""Standalone, auditable reward shaping for APOGEE's 3D landing task."""

from .shaping import (
    LandingOutcome,
    LandingState,
    RewardConfig,
    RewardResult,
    RewardTransition,
    compute_reward,
)

__all__ = [
    "LandingOutcome",
    "LandingState",
    "RewardConfig",
    "RewardResult",
    "RewardTransition",
    "compute_reward",
]
