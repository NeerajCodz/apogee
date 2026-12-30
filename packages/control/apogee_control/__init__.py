"""APOGEE modular control, RL training, and live simulation server package."""

from apogee_control.realistic_controller import (
    ACTION_DIM,
    OBS_DIM,
    AutopilotGains,
    RealisticAutopilot,
    VehicleControllerParams,
    estimate_transverse_inertia,
    load_realistic_config,
    map_thrust_to_throttle_cmd,
    quat_to_rotmat,
    tilt_angle_rad,
)
from apogee_control.realistic_train import (
    REALISTIC_ENV_ID,
    RealisticPolicy,
    RealisticTrainConfig,
    evaluate_policy_on_env,
    list_realistic_checkpoints,
    load_realistic_policy,
    train_realistic,
)

__all__ = [
    "ACTION_DIM",
    "OBS_DIM",
    "REALISTIC_ENV_ID",
    "AutopilotGains",
    "RealisticAutopilot",
    "RealisticPolicy",
    "RealisticTrainConfig",
    "VehicleControllerParams",
    "estimate_transverse_inertia",
    "evaluate_policy_on_env",
    "list_realistic_checkpoints",
    "load_realistic_config",
    "load_realistic_policy",
    "map_thrust_to_throttle_cmd",
    "quat_to_rotmat",
    "tilt_angle_rad",
    "train_realistic",
]
