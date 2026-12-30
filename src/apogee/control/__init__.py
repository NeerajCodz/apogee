"""Physics-aware guidance, navigation, and control for realistic APOGEE rockets."""

from apogee.control.realistic_controller import (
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

__all__ = [
    "ACTION_DIM",
    "OBS_DIM",
    "AutopilotGains",
    "RealisticAutopilot",
    "VehicleControllerParams",
    "estimate_transverse_inertia",
    "load_realistic_config",
    "map_thrust_to_throttle_cmd",
    "quat_to_rotmat",
    "tilt_angle_rad",
]
