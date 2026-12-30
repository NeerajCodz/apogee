"""APOGEE optimal powered-descent guidance (G-FOLD) and Adaptive MPC package."""

from apogee_guidance.adaptive_mpc import (
    AdaptiveMPCConfig,
    AdaptiveMPCController,
    solve_discrete_lqr_gain,
)
from apogee_guidance.gfold import (
    GFOLDConfig,
    GFOLDGuidance,
    GFOLDVehicleParams,
    plan_trajectory,
)

__all__ = [
    "AdaptiveMPCConfig",
    "AdaptiveMPCController",
    "GFOLDConfig",
    "GFOLDGuidance",
    "GFOLDVehicleParams",
    "plan_trajectory",
    "solve_discrete_lqr_gain",
]
