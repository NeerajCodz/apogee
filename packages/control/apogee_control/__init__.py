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
from apogee_control.server import (
    SERVER_VERSION,
    ApogeeStudioServer,
    SimSessionManager,
    TrainingJobManager,
    compute_wind_tunnel_analysis,
    create_server,
)

__all__ = [
    "ACTION_DIM",
    "OBS_DIM",
    "REALISTIC_ENV_ID",
    "SERVER_VERSION",
    "ApogeeStudioServer",
    "AutopilotGains",
    "RealisticAutopilot",
    "RealisticPolicy",
    "RealisticTrainConfig",
    "SimSessionManager",
    "TrainingJobManager",
    "VehicleControllerParams",
    "compute_wind_tunnel_analysis",
    "create_server",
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
