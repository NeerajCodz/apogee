"""Aero-thermal skin heating, radiative cooling, structural stress, and leg hydraulic dampers."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from apogee_aerodynamics import SUTTON_GRAVES_K_EARTH, sutton_graves_heat_flux
from apogee_material import VehicleSpec, get_material

STEFAN_BOLTZMANN_W_M2_K4 = 5.670374419e-8
STANDARD_GRAVITY_MPS2 = 9.80665


@dataclass(frozen=True)
class ThermalLoadOutput:
    """Instantaneous aero-thermal, structural stress, G-load, and leg hydraulic telemetry."""

    aero_heat_flux_w_m2: float
    hull_temp_k: float
    nozzle_temp_k: float
    g_load: float
    axial_g: float
    lateral_g: float
    stress_mpa: float
    yield_strength_mpa: float
    stress_ratio: float
    safety_factor: float
    leg_stroke_m: float
    leg_stroke_vel_mps: float
    leg_load_n: float
    leg_damper_force_n: float


class ThermalAndLoadModel:
    """Tracks Sutton-Graves aero-heating, hull & nozzle thermal balance, structural stress, and leg dampers."""

    def __init__(
        self,
        spec: VehicleSpec,
        *,
        tank_ullage_pressure_pa: float = 300_000.0,
        leg_max_stroke_m: float = 0.45,
        leg_spring_k_n_m: float = 180_000.0,
        leg_damper_c_ns_m: float = 42_000.0,
    ) -> None:
        self.spec = spec
        self._hull_mat = get_material(spec.material_preset)
        self._nozzle_mat = get_material("inconel_718")
        self.tank_ullage_pressure_pa = float(tank_ullage_pressure_pa)
        self.leg_max_stroke_m = float(leg_max_stroke_m)
        self.leg_spring_k_n_m = float(leg_spring_k_n_m)
        self.leg_damper_c_ns_m = float(leg_damper_c_ns_m)

        # Thin-walled cylindrical fuselage shell geometry for structural stress
        r_out = self.spec.hull_radius_m
        t_wall = self.spec.hull_wall_thickness_m
        r_in = max(1e-4, r_out - t_wall)
        self._shell_area_m2 = math.pi * (r_out**2 - r_in**2)
        self._shell_section_mod_m3 = (math.pi * (r_out**4 - r_in**4)) / (4.0 * r_out)
        self._yield_strength_mpa = float(self._hull_mat.yield_strength_mpa or 400.0)

        # Hull skin areal heat capacity C_A = rho * t * c_p [J / (m^2 * K)]
        cp_hull = float(self._hull_mat.specific_heat_j_kg_k or 850.0)
        self._hull_heat_cap_j_m2_k = max(
            1_000.0, self._hull_mat.density_kg_m3 * t_wall * cp_hull
        )
        self._hull_emissivity = float(self._hull_mat.emissivity or 0.45)

        # Inconel 718 thin-walled radiative nozzle extension (~1.2 mm wall)
        cp_noz = float(self._nozzle_mat.specific_heat_j_kg_k or 435.0)
        self._nozzle_heat_cap_j_m2_k = self._nozzle_mat.density_kg_m3 * 0.0012 * cp_noz
        self._nozzle_emissivity = float(self._nozzle_mat.emissivity or 0.72)

        self.hull_temp_k: float = 288.15
        self.nozzle_temp_k: float = 288.15
        self.leg_stroke_m: float = 0.0
        self.leg_stroke_vel_mps: float = 0.0

    def reset(
        self,
        *,
        ambient_temp_k: float = 288.15,
        initial_hull_temp_k: float | None = None,
        initial_nozzle_temp_k: float | None = None,
    ) -> None:
        """Reset skin temperature, nozzle temperature, and landing-leg hydraulic state."""
        t_amb = max(120.0, float(ambient_temp_k))
        self.hull_temp_k = (
            t_amb
            if initial_hull_temp_k is None
            else max(120.0, float(initial_hull_temp_k))
        )
        self.nozzle_temp_k = (
            t_amb
            if initial_nozzle_temp_k is None
            else max(120.0, float(initial_nozzle_temp_k))
        )
        self.leg_stroke_m = 0.0
        self.leg_stroke_vel_mps = 0.0

    def step(
        self,
        *,
        dt_s: float,
        air_density_kgm3: float,
        airspeed_mps: float,
        ambient_temp_k: float,
        throttle: float,
        total_mass_kg: float,
        thrust_body_n: np.ndarray,
        aero_force_body_n: np.ndarray,
        bending_torque_body_nm: np.ndarray,
        ground_contact_n: float = 0.0,
        leg_deploy: float = 0.0,
        sutton_graves_k: float = SUTTON_GRAVES_K_EARTH,
    ) -> ThermalLoadOutput:
        """Advance thermal state, compute G-loads, structural von Mises stress, and leg stroke."""
        t_amb = max(120.0, float(ambient_temp_k))
        rho = max(0.0, float(air_density_kgm3))
        v = max(0.0, float(airspeed_mps))
        u = min(1.0, max(0.0, float(throttle)))
        dt = max(0.0, float(dt_s))

        # 1. Sutton-Graves convective aerodynamic heating rate q_dot = k * sqrt(rho / R_n) * v^3
        q_aero = sutton_graves_heat_flux(
            rho, v, self.spec.hull_radius_m, k_sg=sutton_graves_k
        )

        # 2. Hull skin thermal evolution (aero heating - radiation - atmospheric convection)
        q_rad_hull = (
            self._hull_emissivity
            * STEFAN_BOLTZMANN_W_M2_K4
            * (self.hull_temp_k**4 - t_amb**4)
        )
        h_conv = 12.0 * math.sqrt(rho / 1.225) * (1.0 + 0.15 * math.sqrt(v))
        q_conv_hull = h_conv * (self.hull_temp_k - t_amb)
        # Minor aft thermal soak from glowing engine bell during retropropulsion
        q_engine_soak = 450.0 * (u**1.2)
        if dt > 0.0:
            d_t_hull = (
                (q_aero + q_engine_soak - q_rad_hull - q_conv_hull)
                / self._hull_heat_cap_j_m2_k
            ) * dt
            self.hull_temp_k = min(3500.0, max(120.0, self.hull_temp_k + d_t_hull))

        # 3. Nozzle bell thermal balance (combustion convection vs Stefan-Boltzmann radiative cooling)
        q_rad_noz = (
            self._nozzle_emissivity
            * STEFAN_BOLTZMANN_W_M2_K4
            * (self.nozzle_temp_k**4 - t_amb**4)
        )
        q_conv_noz = 25.0 * math.sqrt(rho / 1.225) * (self.nozzle_temp_k - t_amb)
        if u > 0.01:
            t_gas_eff = t_amb + (1750.0 - t_amb) * (u**0.65)
            h_comb = 2400.0 * (u**0.5)
            q_combust = h_comb * (t_gas_eff - self.nozzle_temp_k)
        else:
            q_combust = 0.0
        if dt > 0.0:
            d_t_noz = (
                (q_combust - q_rad_noz - q_conv_noz) / self._nozzle_heat_cap_j_m2_k
            ) * dt
            self.nozzle_temp_k = min(2400.0, max(120.0, self.nozzle_temp_k + d_t_noz))

        # 4. Axial and lateral proper G-loads (IMU accelerometer felt acceleration)
        f_thrust = np.asarray(thrust_body_n, dtype=np.float64)
        f_aero = np.asarray(aero_force_body_n, dtype=np.float64)
        f_contact = max(0.0, float(ground_contact_n))
        f_proper_body = f_thrust + f_aero + np.array([0.0, 0.0, f_contact])
        mass = max(1.0, float(total_mass_kg))
        a_proper = f_proper_body / mass
        axial_g = float(a_proper[2]) / STANDARD_GRAVITY_MPS2
        lateral_g = (
            math.hypot(float(a_proper[0]), float(a_proper[1])) / STANDARD_GRAVITY_MPS2
        )
        g_load = float(np.linalg.norm(a_proper)) / STANDARD_GRAVITY_MPS2

        # 5. Structural axial + bending + hoop von Mises stress vs material yield strength
        axial_load_n = abs(float(f_thrust[2])) + abs(float(f_aero[2])) + f_contact
        sigma_axial_pa = axial_load_n / self._shell_area_m2

        tau_bend = np.asarray(bending_torque_body_nm, dtype=np.float64)
        moment_bend_nm = math.hypot(float(tau_bend[0]), float(tau_bend[1]))
        # Also include lateral inertial/aero shear bending over half-length lever arm
        lat_shear_n = math.hypot(
            float(f_thrust[0] + f_aero[0]), float(f_thrust[1] + f_aero[1])
        )
        moment_total_nm = moment_bend_nm + lat_shear_n * (
            0.25 * self.spec.hull_length_m
        )
        sigma_bend_pa = moment_total_nm / self._shell_section_mod_m3

        sigma_long_pa = sigma_axial_pa + sigma_bend_pa
        sigma_hoop_pa = (
            self.tank_ullage_pressure_pa * self.spec.hull_radius_m
        ) / self.spec.hull_wall_thickness_m

        sigma_vm_pa = math.sqrt(
            max(
                0.0,
                sigma_long_pa * sigma_long_pa
                - sigma_long_pa * sigma_hoop_pa
                + sigma_hoop_pa * sigma_hoop_pa,
            )
        )
        stress_mpa = sigma_vm_pa * 1e-6
        stress_ratio = stress_mpa / self._yield_strength_mpa
        safety_factor = self._yield_strength_mpa / max(stress_mpa, 1e-6)

        # 6. Landing leg hydraulic damper stroke telemetry
        deploy = min(1.0, max(0.0, float(leg_deploy)))
        leg_load_n = f_contact if deploy > 0.2 else 0.0
        if dt > 0.0:
            # First-order damped hydraulic compression: c * x_dot + k * x = F_contact
            target_stroke = min(
                self.leg_max_stroke_m, leg_load_n / max(1.0, self.leg_spring_k_n_m)
            )
            tau_hyd = self.leg_damper_c_ns_m / max(1.0, self.leg_spring_k_n_m)
            prev_stroke = self.leg_stroke_m
            alpha_h = 1.0 - math.exp(-dt / max(1e-4, tau_hyd))
            self.leg_stroke_m = min(
                self.leg_max_stroke_m,
                max(0.0, prev_stroke + alpha_h * (target_stroke - prev_stroke)),
            )
            self.leg_stroke_vel_mps = (self.leg_stroke_m - prev_stroke) / dt
        else:
            self.leg_stroke_vel_mps = 0.0
        leg_damper_force_n = abs(self.leg_damper_c_ns_m * self.leg_stroke_vel_mps)

        return ThermalLoadOutput(
            aero_heat_flux_w_m2=float(q_aero),
            hull_temp_k=float(self.hull_temp_k),
            nozzle_temp_k=float(self.nozzle_temp_k),
            g_load=float(g_load),
            axial_g=float(axial_g),
            lateral_g=float(lateral_g),
            stress_mpa=float(stress_mpa),
            yield_strength_mpa=float(self._yield_strength_mpa),
            stress_ratio=float(stress_ratio),
            safety_factor=float(safety_factor),
            leg_stroke_m=float(self.leg_stroke_m),
            leg_stroke_vel_mps=float(self.leg_stroke_vel_mps),
            leg_load_n=float(leg_load_n),
            leg_damper_force_n=float(leg_damper_force_n),
        )
