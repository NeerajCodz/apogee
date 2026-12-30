"""Multi-engine cluster propulsion, propellant slosh dynamics, and aero-thermal/load models."""

from apogee_aerodynamics import sutton_graves_heat_flux

from .cluster import (
    DEFAULT_EXHAUST_GAMMA,
    SEA_LEVEL_PRESSURE_PA,
    STANDARD_GRAVITY_MPS2,
    EngineClusterModel,
    EngineClusterOutput,
    isentropic_exit_pressure_ratio,
    solve_supersonic_exit_mach,
)
from .slosh import PropellantSloshModel, SloshOutput
from .thermal import (
    STEFAN_BOLTZMANN_W_M2_K4,
    ThermalAndLoadModel,
    ThermalLoadOutput,
)

__all__ = [
    "DEFAULT_EXHAUST_GAMMA",
    "SEA_LEVEL_PRESSURE_PA",
    "STANDARD_GRAVITY_MPS2",
    "STEFAN_BOLTZMANN_W_M2_K4",
    "EngineClusterModel",
    "EngineClusterOutput",
    "PropellantSloshModel",
    "SloshOutput",
    "ThermalAndLoadModel",
    "ThermalLoadOutput",
    "isentropic_exit_pressure_ratio",
    "solve_supersonic_exit_mach",
    "sutton_graves_heat_flux",
]
