"""Gymnasium environments."""

from gymnasium.envs.registration import register

from .rocket import RocketLandingEnv

register(id="Apogee/RocketLanding-v0", entry_point="apogee.envs:RocketLandingEnv")
__all__ = ["RocketLandingEnv"]
