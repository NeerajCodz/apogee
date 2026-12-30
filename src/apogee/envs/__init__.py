"""Gymnasium environments."""

from gymnasium.envs.registration import register

from .realistic_rocket import RealisticRocketLandingEnv
from .rocket import RocketLandingEnv

register(id="Apogee/RocketLanding-v0", entry_point="apogee.envs:RocketLandingEnv")
register(
    id="Apogee/RealisticRocketLanding-v1",
    entry_point="apogee.envs:RealisticRocketLandingEnv",
)
__all__ = ["RealisticRocketLandingEnv", "RocketLandingEnv"]
