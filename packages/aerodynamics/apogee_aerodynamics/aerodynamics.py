"""Aerodynamic drag, crossflow normal force, CoP-CoM moment, grid fins, and ground effect."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from apogee_material import VehicleSpec

from .atmosphere import AtmosphereState

SUTTON_GRAVES_K_EARTH = 1.7415e-4
SUTTON_GRAVES_K_MARS = 1.898e-4


def sutton_graves_heat_flux(
    density_kgm3: float,
    speed_mps: float,
    nose_radius_m: float,
    *,
    k_sg: float = SUTTON_GRAVES_K_EARTH,
) -> float:
    """Sutton-Graves stagnation-point convective heating rate q_dot = k * sqrt(rho / R_n) * v^3 (W/m^2)."""
    rho = max(0.0, float(density_kgm3))
    v = max(0.0, float(speed_mps))
    r_n = float(nose_radius_m)
    k = max(0.0, float(k_sg))
    if rho <= 0.0 or v <= 0.0 or k <= 0.0:
        return 0.0
    if r_n <= 0.0 or not math.isfinite(r_n):
        raise ValueError("nose_radius_m must be positive and finite")
    return k * math.sqrt(rho / r_n) * (v**3)


def mach_drag_factor(mach: float) -> float:
    """Mach-dependent wave drag multiplier (1.0 subsonic, transonic peak near M=1.05, supersonic plateau)."""
    m = max(0.0, float(mach))
    if m <= 0.6:
        return 1.0
    if m <= 1.05:
        # Smooth transonic drag divergence rising from 1.0 at M=0.6 to 1.85 at M=1.05.
        u = (m - 0.6) / 0.45
        return 1.0 + 0.85 * (u * u * (3.0 - 2.0 * u))
    # Supersonic decay from transonic peak toward realistic bluff-body supersonic wave drag (~1.25).
    return 1.25 + 0.60 / (1.0 + ((m - 1.05) / 0.35) ** 2)


def ground_effect_factor(
    altitude_agl_m: float,
    *,
    gain: float = 0.10,
    scale_m: float = 3.0,
) -> float:
    """Return pad impingement thrust augmentation factor >= 1.0 near the ground."""
    if gain <= 0.0 or scale_m <= 0.0:
        return 1.0
    return 1.0 + gain * math.exp(-max(0.0, float(altitude_agl_m)) / scale_m)


@dataclass(frozen=True)
class AeroOutput:
    """Instantaneous aerodynamic forces, moments, and flow telemetry."""

    force_world_n: np.ndarray
    force_body_n: np.ndarray
    torque_body_nm: np.ndarray
    cop_body_m: np.ndarray
    dynamic_pressure_pa: float
    angle_of_attack_rad: float
    mach: float
    relative_vel_world_mps: np.ndarray
    heat_flux_w_m2: float = 0.0


class AerodynamicsModel:
    """Booster aerodynamics with distinct Center of Pressure (CoP) and grid-fin damping."""

    def __init__(
        self,
        spec: VehicleSpec,
        *,
        cd_axial_base: float = 0.78,
        cd_axial_legs_delta: float = 0.32,
        cd_normal_hull: float = 1.15,
        cn_grid_fins: float = 2.40,
        rotational_damping_coeff: float = 1.25,
    ) -> None:
        self.spec = spec
        self.cd_axial_base = float(cd_axial_base)
        self.cd_axial_legs_delta = float(cd_axial_legs_delta)
        self.cd_normal_hull = float(cd_normal_hull)
        self.cn_grid_fins = float(cn_grid_fins)
        self.rotational_damping_coeff = float(rotational_damping_coeff)

    def _default_cop_body(self) -> np.ndarray:
        """Static aerodynamic Center of Pressure weighted across hull & upper grid fins."""
        hull_weight = self.spec.side_area_m2 * self.cd_normal_hull
        fin_weight = self.spec.grid_fin_area_m2 * self.cn_grid_fins
        z_cop = (fin_weight * self.spec.grid_fin_z_m) / (hull_weight + fin_weight)
        return np.array([0.0, 0.0, z_cop], dtype=np.float64)

    def compute(
        self,
        *,
        vel_world_mps: np.ndarray,
        ang_vel_body_radps: np.ndarray,
        rot_body_to_world: np.ndarray,
        wind_world_mps: np.ndarray,
        atmo: AtmosphereState,
        com_body_m: np.ndarray,
        leg_deploy: float = 0.0,
        sutton_graves_k: float = SUTTON_GRAVES_K_EARTH,
    ) -> AeroOutput:
        """Compute aerodynamic force (world) and torque about live CoM (body)."""
        v_rel_world = np.asarray(vel_world_mps, dtype=np.float64) - np.asarray(
            wind_world_mps, dtype=np.float64
        )
        v_rel_body = rot_body_to_world.T @ v_rel_world
        speed = float(np.linalg.norm(v_rel_body))
        rho = atmo.density_kgm3
        q = 0.5 * rho * speed * speed
        mach = speed / atmo.speed_of_sound_mps if atmo.speed_of_sound_mps > 0.0 else 0.0
        cop_nominal = self._default_cop_body()

        if rho <= 0.0:
            zero = np.zeros(3, dtype=np.float64)
            return AeroOutput(
                force_world_n=zero,
                force_body_n=zero.copy(),
                torque_body_nm=zero.copy(),
                cop_body_m=cop_nominal,
                dynamic_pressure_pa=0.0,
                angle_of_attack_rad=0.0,
                mach=0.0,
                relative_vel_world_mps=v_rel_world,
                heat_flux_w_m2=0.0,
            )

        wave_drag = mach_drag_factor(mach)
        heat_flux = sutton_graves_heat_flux(
            rho, speed, self.spec.hull_radius_m, k_sg=sutton_graves_k
        )

        if speed > 1e-6:
            cos_alpha = min(1.0, max(0.0, abs(float(v_rel_body[2])) / speed))
            alpha = math.acos(cos_alpha)
        else:
            alpha = 0.0

        deploy = min(1.0, max(0.0, float(leg_deploy)))
        cd_axial = (self.cd_axial_base + self.cd_axial_legs_delta * deploy) * wave_drag

        vz = float(v_rel_body[2])
        f_axial_z = -0.5 * rho * self.spec.reference_area_m2 * cd_axial * vz * abs(vz)

        v_lat = np.array([v_rel_body[0], v_rel_body[1], 0.0], dtype=np.float64)
        v_lat_mag = float(np.linalg.norm(v_lat))
        f_hull_lat = (
            -0.5
            * rho
            * self.spec.side_area_m2
            * (self.cd_normal_hull * wave_drag)
            * v_lat_mag
            * v_lat
        )

        f_fin_lat = (
            -0.5 * rho * self.spec.grid_fin_area_m2 * self.cn_grid_fins * speed * v_lat
        )

        f_lat_total = f_hull_lat + f_fin_lat
        force_body = np.array(
            [f_lat_total[0], f_lat_total[1], f_axial_z], dtype=np.float64
        )

        hull_mag = float(np.linalg.norm(f_hull_lat))
        fin_mag = float(np.linalg.norm(f_fin_lat))
        if hull_mag + fin_mag > 1e-9:
            z_cop = (fin_mag * self.spec.grid_fin_z_m) / (hull_mag + fin_mag)
            cop_body = np.array([0.0, 0.0, z_cop], dtype=np.float64)
        else:
            cop_body = cop_nominal

        arm_cop = cop_body - np.asarray(com_body_m, dtype=np.float64)
        torque_cop = np.cross(arm_cop, force_body)

        omega_b = np.asarray(ang_vel_body_radps, dtype=np.float64)
        v_char = speed + 1.5
        fin_arm = abs(self.spec.grid_fin_z_m - float(com_body_m[2]))
        hull_pitch_damp = (
            0.5
            * rho
            * self.rotational_damping_coeff
            * self.spec.hull_radius_m
            * (self.spec.hull_length_m**3 / 12.0)
            * v_char
        )
        fin_pitch_damp = (
            0.5
            * rho
            * self.spec.grid_fin_area_m2
            * self.cn_grid_fins
            * (fin_arm * fin_arm)
            * v_char
        )
        pitch_damp = hull_pitch_damp + fin_pitch_damp
        roll_damp = (
            0.5
            * rho
            * self.spec.grid_fin_area_m2
            * self.cn_grid_fins
            * (0.85 * 0.85)
            * v_char
        )
        torque_damp = -np.array(
            [
                pitch_damp * omega_b[0],
                pitch_damp * omega_b[1],
                roll_damp * omega_b[2],
            ],
            dtype=np.float64,
        )

        torque_body = torque_cop + torque_damp
        force_world = rot_body_to_world @ force_body

        return AeroOutput(
            force_world_n=force_world,
            force_body_n=force_body,
            torque_body_nm=torque_body,
            cop_body_m=cop_body,
            dynamic_pressure_pa=q,
            angle_of_attack_rad=alpha,
            mach=mach,
            relative_vel_world_mps=v_rel_world,
            heat_flux_w_m2=heat_flux,
        )
