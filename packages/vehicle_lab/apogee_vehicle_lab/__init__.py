"""APOGEE parametric custom vehicle architect and Monte Carlo dispersion suite."""

from apogee_vehicle_lab.architect import (
    PROPELLANT_SPECS,
    VEHICLE_PRESETS,
    CustomVehicleParams,
    PropellantSpec,
    build_custom_vehicle_spec,
    design_vehicle,
    design_vehicle_with_spec,
    get_propellant_spec,
    list_propellant_specs,
    list_vehicle_presets,
)
from apogee_vehicle_lab.monte_carlo import (
    CHI2_2DOF_95,
    MonteCarloConfig,
    compute_error_ellipse_95,
    run_monte_carlo,
)

__all__ = [
    "CHI2_2DOF_95",
    "PROPELLANT_SPECS",
    "VEHICLE_PRESETS",
    "CustomVehicleParams",
    "MonteCarloConfig",
    "PropellantSpec",
    "build_custom_vehicle_spec",
    "compute_error_ellipse_95",
    "design_vehicle",
    "design_vehicle_with_spec",
    "get_propellant_spec",
    "list_propellant_specs",
    "list_vehicle_presets",
    "run_monte_carlo",
]
