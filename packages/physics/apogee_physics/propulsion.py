"""Rocket propulsion, TVC gimbal dynamics, Tsiolkovsky propellant burn, and RCS."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from apogee_aerodynamics import ground_effect_factor
from apogee_material import VehicleSpec

STANDARD_GRAVITY_MPS2 = 9.80665
SEA_LEVEL_PRESSURE_PA = 101_325.0


@dataclass(frozen=True)
class PropulsionOutput:
    """Instantaneous propulsion forces, TVC/RCS torques, burn rate, and thermal state."""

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


class PropulsionModel:
    """Throttle-lagged liquid rocket engine with 2-axis TVC, ground effect, and roll RCS.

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
        ground_effect_gain: float = 0.10,
        ground_effect_scale_m: float = 3.0,
    ) -> None:
        self.spec = spec
        self.ground_effect_gain = float(ground_effect_gain)
        self.ground_effect_scale_m = float(ground_effect_scale_m)
        self.throttle = 0.0
        self.gimbal_rad = np.zeros(2, dtype=np.float64)
        self.lox_kg = spec.lox_tank.max_propellant_kg
        self.rp1_kg = spec.rp1_tank.max_propellant_kg
        self.nozzle_temp_k = 295.0
        self.total_burned_kg = 0.0

    def reset(
        self,
        *,
        propellant_fraction: float = 0.85,
        initial_throttle: float = 0.0,
        ambient_temp_k: float = 288.15,
    ) -> None:
        """Initialize propellant load, gimbal state, throttle lag, and nozzle temperature."""
        frac = float(propellant_fraction)
        if not math.isfinite(frac) or not 0.0 <= frac <= 1.0:
            raise ValueError("propellant_fraction must lie in [0, 1]")
        self.lox_kg = self.spec.lox_tank.max_propellant_kg * frac
        self.rp1_kg = self.spec.rp1_tank.max_propellant_kg * frac
        self.throttle = min(1.0, max(0.0, float(initial_throttle)))
        self.gimbal_rad = np.zeros(2, dtype=np.float64)
        self.nozzle_temp_k = float(ambient_temp_k)
        self.total_burned_kg = 0.0

    @property
    def propellant_kg(self) -> float:
        return self.lox_kg + self.rp1_kg

    def isp_at_pressure(self, ambient_pressure_pa: float) -> float:
        """Interpolate specific impulse between sea level and vacuum."""
        p_ratio = min(1.0, max(0.0, float(ambient_pressure_pa) / SEA_LEVEL_PRESSURE_PA))
        return (
            self.spec.isp_vac_s - (self.spec.isp_vac_s - self.spec.isp_sl_s) * p_ratio
        )

    def _command_to_target_throttle(self, throttle_cmd: float) -> float:
        u = 0.5 * (min(1.0, max(-1.0, float(throttle_cmd))) + 1.0)
        cutoff = 0.02
        if u <= cutoff:
            return 0.0
        return self.spec.min_throttle + (1.0 - self.spec.min_throttle) * (
            (u - cutoff) / (1.0 - cutoff)
        )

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
        """Advance engine, gimbal, propellant depletion, and thermal state by ``dt_s``."""
        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        isp_s = self.isp_at_pressure(ambient_pressure_pa)

        # 1. Gimbal slew-rate-limited actuator update
        gimbal_target = act[1:3] * self.spec.max_gimbal_rad
        max_delta = self.spec.gimbal_rate_limit_rad_s * dt_s
        delta = np.clip(gimbal_target - self.gimbal_rad, -max_delta, max_delta)
        self.gimbal_rad = np.clip(
            self.gimbal_rad + delta,
            -self.spec.max_gimbal_rad,
            self.spec.max_gimbal_rad,
        )

        # 2. Throttle first-order lag with strict zero-propellant flameout
        avail_prop = self.lox_kg + self.rp1_kg
        if avail_prop <= 0.0:
            self.throttle = 0.0
            base_thrust_n = 0.0
            mdot = 0.0
            dm_burned = 0.0
        else:
            target_throttle = self._command_to_target_throttle(float(act[0]))
            if self.spec.throttle_tau_s > 0.0:
                alpha = 1.0 - math.exp(-dt_s / self.spec.throttle_tau_s)
                self.throttle += alpha * (target_throttle - self.throttle)
            else:
                self.throttle = target_throttle
            if target_throttle == 0.0 and self.throttle < 1e-4:
                self.throttle = 0.0

            base_thrust_n = (
                self.throttle * self.spec.max_thrust_n * (isp_s / self.spec.isp_sl_s)
            )
            mdot = (
                base_thrust_n / (isp_s * STANDARD_GRAVITY_MPS2)
                if base_thrust_n > 0.0
                else 0.0
            )
            dm_req = mdot * dt_s
            if dm_req > avail_prop and dm_req > 0.0:
                burn_scale = avail_prop / dm_req
                base_thrust_n *= burn_scale
                mdot = avail_prop / dt_s if dt_s > 0.0 else 0.0
                dm_burned = avail_prop
                self.lox_kg = 0.0
                self.rp1_kg = 0.0
                self.throttle = 0.0
            else:
                dm_burned = dm_req
                lox_share = self.spec.of_mixture_ratio / (
                    1.0 + self.spec.of_mixture_ratio
                )
                dm_lox = min(self.lox_kg, dm_burned * lox_share)
                dm_rp1 = min(self.rp1_kg, dm_burned - dm_lox)
                remainder = dm_burned - (dm_lox + dm_rp1)
                if remainder > 1e-12:
                    extra_lox = min(self.lox_kg - dm_lox, remainder)
                    dm_lox += extra_lox
                    remainder -= extra_lox
                    extra_rp1 = min(self.rp1_kg - dm_rp1, remainder)
                    dm_rp1 += extra_rp1
                self.lox_kg = max(0.0, self.lox_kg - dm_lox)
                self.rp1_kg = max(0.0, self.rp1_kg - dm_rp1)
                dm_burned = dm_lox + dm_rp1

        self.total_burned_kg += dm_burned

        # 3. Ground-effect thrust augmentation near landing pad
        if base_thrust_n > 0.0:
            ge_factor = ground_effect_factor(
                altitude_agl_m,
                gain=self.ground_effect_gain,
                scale_m=self.ground_effect_scale_m,
            )
        else:
            ge_factor = 1.0
        thrust_n = base_thrust_n * ge_factor

        # 4. Thrust vector in body frame & exact TVC torque r_(nozzle->CoM) x F
        gp, gy = float(self.gimbal_rad[0]), float(self.gimbal_rad[1])
        thrust_dir_body = np.array(
            [
                -math.sin(gp) * math.cos(gy),
                math.sin(gy),
                math.cos(gp) * math.cos(gy),
            ],
            dtype=np.float64,
        )
        thrust_body = thrust_n * thrust_dir_body
        thrust_world = rot_body_to_world @ thrust_body

        nozzle_pos = np.array([0.0, 0.0, self.spec.nozzle_z_m], dtype=np.float64)
        lever_arm = nozzle_pos - np.asarray(com_body_m, dtype=np.float64)
        tvc_torque_body = np.cross(lever_arm, thrust_body)

        # 5. Top-mounted cold-gas nitrogen RCS roll torque
        rcs_torque_body = np.array(
            [0.0, 0.0, float(act[3]) * self.spec.rcs_roll_torque_nm],
            dtype=np.float64,
        )
        total_torque_body = tvc_torque_body + rcs_torque_body

        # 6. Nozzle thermal model
        t_amb = max(120.0, float(ambient_temp_k))
        t_eq = t_amb + (1650.0 - t_amb) * (self.throttle**0.75)
        tau_th = 2.0 if self.throttle > 0.05 else 6.0
        self.nozzle_temp_k += (1.0 - math.exp(-dt_s / tau_th)) * (
            t_eq - self.nozzle_temp_k
        )

        return PropulsionOutput(
            thrust_n=float(thrust_n),
            thrust_vector_body_n=thrust_body,
            thrust_vector_world_n=thrust_world,
            tvc_torque_body_nm=tvc_torque_body,
            rcs_torque_body_nm=rcs_torque_body,
            total_torque_body_nm=total_torque_body,
            throttle=float(self.throttle),
            gimbal_rad=self.gimbal_rad.copy(),
            isp_s=float(isp_s),
            mass_flow_kg_s=float(mdot),
            dm_burned_kg=float(dm_burned),
            lox_kg=float(self.lox_kg),
            rp1_kg=float(self.rp1_kg),
            nozzle_temp_k=float(self.nozzle_temp_k),
            ground_effect_factor=float(ge_factor),
        )
