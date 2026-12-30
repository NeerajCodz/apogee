"""Rocket propulsion, TVC gimbal dynamics, Tsiolkovsky propellant burn, multi-engine cluster, and RCS."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from apogee_material import VehicleSpec
from apogee_propulsion import (
    SEA_LEVEL_PRESSURE_PA,
    STANDARD_GRAVITY_MPS2,
    EngineClusterModel,
)


@dataclass(frozen=True)
class PropulsionOutput:
    """Instantaneous propulsion forces, TVC/RCS torques, burn rate, cluster, and thermal state."""

    thrust_n: float
    thrust_vector_body_n: np.ndarray
    thrust_vector_world_n: np.ndarray
    tvc_torque_body_nm: np.ndarray
    rcs_torque_body_nm: np.ndarray
    total_torque_body_nm: np.ndarray
    throttle: float
    gimbal_rad: np.ndarray
    isp_s: float
    mass_flow_kg_s: float
    dm_burned_kg: float
    lox_kg: float
    rp1_kg: float
    nozzle_temp_k: float
    ground_effect_factor: float
    chamber_pressure_pa: float = 0.0
    exit_pressure_pa: float = 0.0
    pressure_ratio: float = 0.0
    engine_health: tuple[bool, ...] = (True,)
    per_engine_throttle: tuple[float, ...] = (0.0,)
    asymmetric_torque_body_nm: np.ndarray | None = None


class PropulsionModel:
    """Throttle-lagged liquid rocket engine (or multi-engine cluster) with 2-axis TVC, ground effect, and roll RCS.

    Action convention (4D normalized in ``[-1, 1]``):
      - ``action[0]``: throttle command (``<= -0.96`` -> engine cutoff, else ``[min_throttle, 1.0]``)
      - ``action[1]``: TVC pitch gimbal (positive -> ``+tau_y`` around body +Y, tilts nose toward +X)
      - ``action[2]``: TVC yaw gimbal (positive -> ``+tau_x`` around body +X, tilts nose toward -Y)
      - ``action[3]``: cold-gas RCS roll command (positive -> ``+tau_z`` around body +Z)
    """

    def __init__(
        self,
        spec: VehicleSpec,
        *,
        engine_cluster: str | int | None = None,
        ground_effect_gain: float = 0.10,
        ground_effect_scale_m: float = 3.0,
    ) -> None:
        self.spec = spec
        self.ground_effect_gain = float(ground_effect_gain)
        self.ground_effect_scale_m = float(ground_effect_scale_m)
        self.cluster = EngineClusterModel(
            spec,
            engine_cluster=engine_cluster,
            ground_effect_gain=self.ground_effect_gain,
            ground_effect_scale_m=self.ground_effect_scale_m,
        )

    @property
    def num_engines(self) -> int:
        return self.cluster.num_engines

    @property
    def throttle(self) -> float:
        return self.cluster.throttle

    @throttle.setter
    def throttle(self, value: float) -> None:
        self.cluster.throttle = float(value)

    @property
    def gimbal_rad(self) -> np.ndarray:
        return self.cluster.gimbal_rad

    @property
    def lox_kg(self) -> float:
        return self.cluster.lox_kg

    @property
    def rp1_kg(self) -> float:
        return self.cluster.rp1_kg

    @property
    def nozzle_temp_k(self) -> float:
        return self.cluster.nozzle_temp_k

    @property
    def total_burned_kg(self) -> float:
        return self.cluster.total_burned_kg

    @property
    def propellant_kg(self) -> float:
        return self.cluster.propellant_kg

    @property
    def engine_health(self) -> list[bool]:
        return self.cluster.engine_health

    @property
    def engine_throttles(self) -> np.ndarray:
        return self.cluster.engine_throttles.copy()

    @property
    def pressure_ratio(self) -> float:
        return self.cluster.pressure_ratio

    @property
    def chamber_pressure_pa(self) -> float:
        return self.cluster.chamber_pressure_pa

    @property
    def exit_pressure_pa(self) -> float:
        return self.cluster.exit_pressure_pa

    def kill_engine(self, idx: int) -> None:
        """Fail engine ``idx`` in the propulsion cluster."""
        self.cluster.kill_engine(idx)

    def restore_engine(self, idx: int) -> None:
        """Restore engine ``idx`` in the propulsion cluster."""
        self.cluster.restore_engine(idx)

    def reset(
        self,
        *,
        propellant_fraction: float = 0.85,
        initial_throttle: float = 0.0,
        ambient_temp_k: float = 288.15,
    ) -> None:
        """Initialize propellant load, cluster health, gimbal state, throttle lag, and nozzle temperature."""
        self.cluster.reset(
            propellant_fraction=propellant_fraction,
            initial_throttle=initial_throttle,
            ambient_temp_k=ambient_temp_k,
        )

    def isp_at_pressure(self, ambient_pressure_pa: float) -> float:
        """Interpolate specific impulse between sea level and vacuum."""
        return self.cluster.isp_at_pressure(ambient_pressure_pa)

    def _command_to_target_throttle(self, throttle_cmd: float) -> float:
        return self.cluster._command_to_target_throttle(throttle_cmd)

    def step(
        self,
        *,
        dt_s: float,
        action: np.ndarray,
        ambient_pressure_pa: float,
        ambient_temp_k: float,
        com_body_m: np.ndarray,
        altitude_agl_m: float,
        rot_body_to_world: np.ndarray,
    ) -> PropulsionOutput:
        """Advance engine cluster, gimbal, propellant depletion, and thermal state by ``dt_s``."""
        out = self.cluster.step(
            dt_s=dt_s,
            action=action,
            ambient_pressure_pa=ambient_pressure_pa,
            ambient_temp_k=ambient_temp_k,
            com_body_m=com_body_m,
            altitude_agl_m=altitude_agl_m,
            rot_body_to_world=rot_body_to_world,
        )
        return PropulsionOutput(
            thrust_n=out.thrust_n,
            thrust_vector_body_n=out.thrust_vector_body_n,
            thrust_vector_world_n=out.thrust_vector_world_n,
            tvc_torque_body_nm=out.tvc_torque_body_nm,
            rcs_torque_body_nm=out.rcs_torque_body_nm,
            total_torque_body_nm=out.total_torque_body_nm,
            throttle=out.throttle,
            gimbal_rad=out.gimbal_rad,
            isp_s=out.isp_s,
            mass_flow_kg_s=out.mass_flow_kg_s,
            dm_burned_kg=out.dm_burned_kg,
            lox_kg=out.lox_kg,
            rp1_kg=out.rp1_kg,
            nozzle_temp_k=out.nozzle_temp_k,
            ground_effect_factor=out.ground_effect_factor,
            chamber_pressure_pa=out.chamber_pressure_pa,
            exit_pressure_pa=out.exit_pressure_pa,
            pressure_ratio=out.pressure_ratio,
            engine_health=out.engine_health,
            per_engine_throttle=tuple(float(x) for x in out.per_engine_throttle),
            asymmetric_torque_body_nm=out.asymmetric_torque_body_nm,
        )


__all__ = [
    "SEA_LEVEL_PRESSURE_PA",
    "STANDARD_GRAVITY_MPS2",
    "PropulsionModel",
    "PropulsionOutput",
]
