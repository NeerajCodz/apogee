"""Gymnasium environments."""

from apogee_catch_tower import CatchTowerEnv, DualBoosterEnv
from gymnasium.envs.registration import register

from .realistic_rocket import RealisticRocketLandingEnv
from .rocket import RocketLandingEnv

register(id="Apogee/RocketLanding-v0", entry_point="apogee.envs:RocketLandingEnv")
register(
    id="Apogee/RealisticRocketLanding-v1",
    entry_point="apogee.envs:RealisticRocketLandingEnv",
)
register(
    id="Apogee/CatchTowerLanding-v1",
    entry_point="apogee_catch_tower:CatchTowerEnv",
)
register(
    id="Apogee/DualBoosterLanding-v1",
    entry_point="apogee_catch_tower:DualBoosterEnv",
)
__all__ = [
    "CatchTowerEnv",
    "DualBoosterEnv",
    "RealisticRocketLandingEnv",
    "RocketLandingEnv",
]
