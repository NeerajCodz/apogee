"""Adaptive Model Predictive / Finite-Horizon LQR flight controller for APOGEE.

Designed specifically for challenging Phase 2 scenarios:
- Moving offshore drone ship (ASDS) deck tracking with heave/pitch/roll preview
- Mid-flight engine-out asymmetric thrust torque & thrust-ceiling compensation
- Lateral propellant slosh CoM shift feedforward + online disturbance torque observer
- Multi-planet gravity & low-g pulsed descent support
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from apogee_material import VehicleSpec

from apogee_guidance.gfold import (
    OBS_DIM,
    GFOLDVehicleParams,
    _estimate_transverse_inertia,
    _map_thrust_to_throttle_cmd,
    _quat_to_rotmat,
)

_POS = slice(0, 3)
_VEL = slice(3, 6)
_QUAT = slice(6, 10)
_ANG_VEL = slice(10, 13)
_FUEL_FRAC = 13
_COM_Z = 14
_WIND = slice(15, 18)
_GIMBAL = slice(18, 20)
_Q_KPA = 20
_ALT_AGL = 21

_F32 = np.finfo(np.float32)


def solve_discrete_lqr_gain(
    a_mat: np.ndarray,
    b_mat: np.ndarray,
    q_mat: np.ndarray,
    r_mat: np.ndarray,
    horizon: int = 35,
) -> np.ndarray:
    """Solve finite-horizon discrete-time Riccati recursion and return K_0."""
    p_mat = np.asarray(q_mat, dtype=np.float64).copy()
    a = np.asarray(a_mat, dtype=np.float64)
    b = np.asarray(b_mat, dtype=np.float64)
    q = np.asarray(q_mat, dtype=np.float64)
    r = np.asarray(r_mat, dtype=np.float64)

    k_gain = np.zeros((b.shape[1], a.shape[1]), dtype=np.float64)
    for _ in range(max(1, int(horizon))):
        bt_p = b.T @ p_mat
        s_mat = r + bt_p @ b
        k_gain = np.linalg.solve(s_mat, bt_p @ a)
        p_mat = q + a.T @ p_mat @ (a - b @ k_gain)
    return k_gain


@dataclass(frozen=True)
class AdaptiveMPCConfig:
    """Horizon, LQR weights, disturbance observer, and safety limits for Adaptive MPC."""

    mpc_horizon: int = 32
    mpc_dt_s: float = 0.15
    q_xy_pos: float = 1.4
    q_xy_vel: float = 3.2
    r_xy_accel: float = 1.8
    q_z_pos: float = 2.0
    q_z_vel: float = 5.5
    r_z_accel: float = 0.65

    max_descent_speed_mps: float = 16.0
    max_ascent_speed_mps: float = 4.0
    braking_margin: float = 0.44
    flare_alt_m: float = 5.0
    touchdown_speed_mps: float = 0.50
    max_tilt_deg: float = 19.0
    touchdown_max_tilt_deg: float = 2.5
    deck_align_alt_m: float = 2.2
    deck_align_max_deg: float = 3.5

    # Online torque disturbance observer (compensates engine-out asymmetry + slosh)
    torque_obs_gain: float = 0.06
    torque_obs_leak: float = 0.97
    max_torque_bias_nm: float = 25_000.0
    slosh_ff_gain: float = 1.0
    wind_ff_gain: float = 0.85
    max_wind_ff_accel_mps2: float = 3.8

    # Inner attitude loop
    att_kp: float = 1.70
    att_rate_kd: float = 2.65
    max_slew_rate_radps: float = 0.43
    roll_kd: float = 2.5
    gimbal_rate_damping: float = 0.05

    # Touchdown cutoff latch
    cutoff_alt_m: float = 0.04
    cutoff_vz_mps: float = 0.70
    cutoff_vxy_mps: float = 0.70
    cutoff_tilt_deg: float = 7.5


class AdaptiveMPCController:
    """Receding-horizon LQR/MPC with drone-ship tracking, slosh & engine-out adaptation."""

    def __init__(
        self,
        params: GFOLDVehicleParams | None = None,
        config: AdaptiveMPCConfig | None = None,
    ) -> None:
        self.params = params if params is not None else GFOLDVehicleParams()
        self.config = config if config is not None else AdaptiveMPCConfig()

        # Precompute nominal discrete double-integrator finite-horizon MPC gains
        dt = self.config.mpc_dt_s
        a_1d = np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float64)
        b_1d = np.array([[0.5 * dt * dt], [dt]], dtype=np.float64)
        self._k_xy_base = solve_discrete_lqr_gain(
            a_1d,
            b_1d,
            np.diag([self.config.q_xy_pos, self.config.q_xy_vel]),
            np.array([[self.config.r_xy_accel]]),
            horizon=self.config.mpc_horizon,
        )[0]
        self._k_z_base = solve_discrete_lqr_gain(
            a_1d,
            b_1d,
            np.diag([self.config.q_z_pos, self.config.q_z_vel]),
            np.array([[self.config.r_z_accel]]),
            horizon=self.config.mpc_horizon,
        )[0]

        # Online adaptive state (reset per episode)
        self._torque_dist_est_xy = np.zeros(2, dtype=np.float64)
        self._prev_omega_b: np.ndarray | None = None
        self._prev_cmd_torque_xy = np.zeros(2, dtype=np.float64)
        self._prev_pad_vel: np.ndarray | None = None
        self._pad_accel_est = np.zeros(3, dtype=np.float64)
        self._vz_integral = 0.0
        self._touchdown_latched = False
        self._pulse_engine_on = True
        self.last_diagnostics: dict[str, Any] = {}

    @classmethod
    def from_env(
        cls, env: Any, config: AdaptiveMPCConfig | None = None
    ) -> AdaptiveMPCController:
        """Build an AdaptiveMPCController matched to a live APOGEE Gymnasium env."""
        raw = getattr(env, "unwrapped", env)
        vehicle = getattr(raw, "vehicle_spec", getattr(raw, "vehicle", None))
        atmosphere = getattr(raw, "atmosphere", None)
        propulsion = getattr(raw, "propulsion", None)
        planet = getattr(atmosphere, "planet", None)
        planet_key = str(getattr(planet, "key", "earth"))
        gravity = float(
            getattr(
                raw,
                "gravity_mps2",
                getattr(
                    atmosphere,
                    "gravity_surface_mps2",
                    getattr(planet, "gravity_surface_mps2", 9.80665),
                ),
            )
        )
        model = getattr(raw, "model", None)
        phys_dt = float(
            getattr(getattr(model, "opt", None), "timestep", 0.005)
            if model is not None
            else 0.005
        )
        substeps = int(getattr(raw, "control_substeps", 4))
        dt_s = max(1e-4, phys_dt * substeps)

        if isinstance(vehicle, VehicleSpec):
            params = GFOLDVehicleParams.from_vehicle_spec(
                vehicle, planet=planet_key, gravity_mps2=gravity, dt_s=dt_s
            )
        else:
            params = GFOLDVehicleParams(
                dry_mass_kg=float(getattr(vehicle, "dry_mass_kg", 1850.0)),
                max_propellant_kg=float(getattr(vehicle, "max_propellant_kg", 1800.0)),
                max_thrust_n=float(
                    getattr(
                        propulsion,
                        "max_thrust_n",
                        getattr(vehicle, "max_thrust_n", 75000.0),
                    )
                ),
                min_throttle=float(
                    getattr(
                        propulsion,
                        "min_throttle",
                        getattr(vehicle, "min_throttle", 0.20),
                    )
                ),
                max_gimbal_rad=float(
                    getattr(
                        propulsion,
                        "max_gimbal_rad",
                        getattr(vehicle, "max_gimbal_rad", math.radians(10.0)),
                    )
                ),
                nozzle_z_m=float(getattr(vehicle, "nozzle_z_m", -6.75)),
                foot_z_m=float(getattr(vehicle, "foot_z_m", -7.2)),
                hull_length_m=float(getattr(vehicle, "hull_length_m", 12.0)),
                hull_radius_m=float(getattr(vehicle, "hull_radius_m", 0.60)),
                gravity_mps2=gravity,
                planet_radius_m=float(getattr(planet, "radius_m", 6_371_000.0)),
                air_density_kgm3=float(
                    getattr(planet, "sea_level_density_kgm3", 1.225)
                ),
                dt_s=dt_s,
                planet_key=planet_key,
            )
        return cls(params=params, config=config)

    def reset(self) -> None:
        """Reset disturbance observers, integrators, and touchdown latch."""
        self._torque_dist_est_xy = np.zeros(2, dtype=np.float64)
        self._prev_omega_b = None
        self._prev_cmd_torque_xy = np.zeros(2, dtype=np.float64)
        self._prev_pad_vel = None
        self._pad_accel_est = np.zeros(3, dtype=np.float64)
        self._vz_integral = 0.0
        self._touchdown_latched = False
        self._pulse_engine_on = True
        self.last_diagnostics = {}

    @staticmethod
    def _validate_obs(observation: np.ndarray) -> np.ndarray:
        state = np.asarray(observation)
        if (
            state.shape != (OBS_DIM,)
            or state.dtype.kind not in "iuf"
            or not np.isfinite(state).all()
            or np.any(state > _F32.max)
            or np.any(state < -_F32.max)
        ):
            raise ValueError(
                f"expected {OBS_DIM} finite real float32-range observation components"
            )
        return state.astype(np.float64)

    def compute_action(
        self,
        observation: np.ndarray,
        info: dict[str, Any] | None = None,
    ) -> np.ndarray:
        """Compute bounded float32 action [throttle, gimbal_pitch, gimbal_yaw, rcs_roll]."""
        obs = self._validate_obs(observation)
        p = self.params
        cfg = self.config
        phys = info.get("physics", {}) if isinstance(info, dict) else {}

        pos = obs[_POS]
        vel = obs[_VEL]
        quat = obs[_QUAT]
        ang_vel = obs[_ANG_VEL]
        fuel_frac = float(np.clip(obs[_FUEL_FRAC], 0.0, 1.0))
        com_z = float(obs[_COM_Z])
        wind = obs[_WIND]
        gimbal_now = obs[_GIMBAL]
        q_kpa = max(0.0, float(obs[_Q_KPA]))
        alt_agl = float(obs[_ALT_AGL])

        rot_b2w = _quat_to_rotmat(quat)
        rot_w2b = rot_b2w.T
        body_z_world = rot_b2w[:, 2]
        tilt = math.acos(float(np.clip(body_z_world[2], -1.0, 1.0)))
        omega_b = rot_w2b @ ang_vel

        # Live mass, gravity, inertia, CoM (including lateral slosh offset!), and engine health
        if "mass_kg" in phys and phys["mass_kg"] is not None:
            mass_kg = max(1.0, float(phys["mass_kg"]))
        else:
            mass_kg = max(1.0, p.dry_mass_kg + fuel_frac * p.max_propellant_kg)

        if "gravity_world_mps2" in phys and phys["gravity_world_mps2"] is not None:
            grav_vec = np.asarray(phys["gravity_world_mps2"], dtype=np.float64)
            gravity = max(0.05, float(-grav_vec[2]))
        else:
            h_eff = max(0.0, alt_agl)
            ratio = p.planet_radius_m / (p.planet_radius_m + h_eff)
            gravity = max(0.05, p.gravity_mps2 * ratio * ratio)

        if "inertia_diag_kgm2" in phys and phys["inertia_diag_kgm2"] is not None:
            inertia_diag = np.asarray(phys["inertia_diag_kgm2"], dtype=np.float64)
            i_xy = max(10.0, 0.5 * float(inertia_diag[0] + inertia_diag[1]))
        else:
            i_xy = _estimate_transverse_inertia(
                mass_kg, p.hull_length_m, p.hull_radius_m, com_z
            )

        com_body = (
            np.asarray(phys["com_body_m"], dtype=np.float64)
            if "com_body_m" in phys and phys["com_body_m"] is not None
            else np.array([0.0, 0.0, com_z], dtype=np.float64)
        )
        if "slosh_xy_m" in phys and phys["slosh_xy_m"] is not None:
            slosh_xy = np.asarray(phys["slosh_xy_m"], dtype=np.float64)[:2]
        else:
            slosh_xy = com_body[:2].copy()
        lever_arm_m = max(0.5, float(com_body[2]) - p.nozzle_z_m)

        # Engine-out cluster capacity detection
        engine_health = phys.get("engine_health")
        if isinstance(engine_health, (list, tuple)) and len(engine_health) > 0:
            active_count = sum(1 for h in engine_health if bool(h))
            active_frac = max(0.15, active_count / len(engine_health))
        else:
            active_frac = 1.0
        eff_max_thrust_n = p.max_thrust_n * active_frac

        # Update online angular-torque disturbance observer using ACTUAL realized
        # gimbal and thrust (so throttle lag and gimbal slew never trigger false bias).
        thrust_actual_n = float(phys.get("thrust_n", 0.0) or 0.0)
        if self._prev_omega_b is not None and alt_agl > 0.4:
            alpha_meas_xy = (omega_b[:2] - self._prev_omega_b[:2]) / max(1e-4, p.dt_s)
            tau_meas_xy = i_xy * alpha_meas_xy
            gp_now, gy_now = float(gimbal_now[0]), float(gimbal_now[1])
            t_obs = thrust_actual_n if thrust_actual_n > 1.0 else 0.0
            tau_tvc_realized_xy = np.array(
                [
                    lever_arm_m * t_obs * math.sin(gy_now) - float(slosh_xy[1]) * t_obs,
                    lever_arm_m * t_obs * math.sin(gp_now) * math.cos(gy_now)
                    + float(slosh_xy[0]) * t_obs,
                ],
                dtype=np.float64,
            )
            tau_residual = tau_meas_xy - tau_tvc_realized_xy
            if float(np.linalg.norm(omega_b[:2])) < 0.35:
                self._torque_dist_est_xy = (
                    cfg.torque_obs_leak * self._torque_dist_est_xy
                    + cfg.torque_obs_gain * (tau_residual - self._torque_dist_est_xy)
                )
                self._torque_dist_est_xy = np.clip(
                    self._torque_dist_est_xy,
                    -cfg.max_torque_bias_nm,
                    cfg.max_torque_bias_nm,
                )
        elif alt_agl <= 0.4:
            self._torque_dist_est_xy *= 0.85
        self._prev_omega_b = omega_b.copy()

        # Moving offshore drone ship pose, velocity, and heave acceleration estimate
        pad_pos = (
            np.asarray(phys["pad_pos_m"], dtype=np.float64)
            if "pad_pos_m" in phys and phys["pad_pos_m"] is not None
            else np.zeros(3, dtype=np.float64)
        )
        pad_vel = (
            np.asarray(phys["pad_vel_mps"], dtype=np.float64)
            if "pad_vel_mps" in phys and phys["pad_vel_mps"] is not None
            else np.zeros(3, dtype=np.float64)
        )
        pad_quat = (
            np.asarray(phys["pad_quat_wxyz"], dtype=np.float64)
            if "pad_quat_wxyz" in phys and phys["pad_quat_wxyz"] is not None
            else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        )
        if self._prev_pad_vel is not None:
            raw_pad_acc = (pad_vel - self._prev_pad_vel) / max(1e-4, p.dt_s)
            self._pad_accel_est = 0.75 * self._pad_accel_est + 0.25 * np.clip(
                raw_pad_acc, -3.0, 3.0
            )
        self._prev_pad_vel = pad_vel.copy()

        # Relative kinematics wrt moving pad deck
        rel_pos_xy = pos[:2] - pad_pos[:2]
        rel_vel_xy = vel[:2] - pad_vel[:2]
        rel_alt = max(0.0, alt_agl)
        rel_vz = float(vel[2] - pad_vel[2])
        horiz_dist = float(np.linalg.norm(rel_pos_xy))
        horiz_speed = float(np.linalg.norm(rel_vel_xy))

        # Touchdown cutoff latch (relative to moving deck)
        ground_contact_n = float(phys.get("ground_contact_n", 0.0) or 0.0)
        on_pad = (
            (rel_alt <= cfg.cutoff_alt_m or ground_contact_n > 0.05 * mass_kg * gravity)
            and horiz_dist <= p.pad_radius_m
            and abs(rel_vz) <= cfg.cutoff_vz_mps
            and horiz_speed <= cfg.cutoff_vxy_mps
            and tilt <= math.radians(cfg.cutoff_tilt_deg)
        )
        if on_pad:
            self._touchdown_latched = True
        elif rel_alt > 1.2:
            self._touchdown_latched = False

        if self._touchdown_latched:
            self._prev_cmd_torque_xy[:] = 0.0
            rcs_roll = float(np.clip(-cfg.roll_kd * float(omega_b[2]), -1.0, 1.0))
            self.last_diagnostics = {
                "phase": "touchdown_cutoff",
                "mass_kg": mass_kg,
                "active_engine_frac": active_frac,
                "torque_dist_est_nm": self._torque_dist_est_xy.tolist(),
                "desired_thrust_n": 0.0,
            }
            return np.array([-1.0, 0.0, 0.0, rcs_roll], dtype=np.float32)

        # --- Vertical Receding-Horizon MPC & Heave Tracking ---
        max_accel = eff_max_thrust_n / mass_kg
        min_engine_accel = p.min_throttle * max_accel
        low_g_regime = min_engine_accel > 0.92 * gravity
        net_brake = max(0.5, 0.80 * max_accel - gravity)

        lat_urgency = max(0.0, horiz_dist - 0.8) + 0.5 * max(0.0, horiz_speed - 0.6)
        divert_buffer = 0.0 if low_g_regime else min(12.0, 1.15 * lat_urgency)
        eff_alt = max(0.0, rel_alt - divert_buffer)
        grav_scale = min(1.0, max(0.32, math.sqrt(gravity / 9.80665)))

        if rel_alt <= cfg.flare_alt_m and divert_buffer < 0.6:
            flare_frac = float(np.clip(rel_alt / max(0.5, cfg.flare_alt_m), 0.0, 1.0))
            flare_top = max(
                cfg.touchdown_speed_mps, 0.28 * grav_scale * cfg.flare_alt_m
            )
            target_rel_vz = -(
                cfg.touchdown_speed_mps
                + flare_frac * (flare_top - cfg.touchdown_speed_mps)
            )
            phase = "mpc_deck_flare"
        else:
            v_brake = math.sqrt(2.0 * cfg.braking_margin * net_brake * eff_alt)
            v_glide = 0.28 * grav_scale * eff_alt + cfg.touchdown_speed_mps
            v_desc = min(cfg.max_descent_speed_mps, v_brake, v_glide)
            if divert_buffer >= 0.6 and rel_alt < divert_alt_threshold(divert_buffer):
                target_rel_vz = float(
                    np.clip(
                        0.6 * (divert_buffer + 1.5 - rel_alt),
                        -1.2,
                        cfg.max_ascent_speed_mps,
                    )
                )
                phase = "mpc_divert"
            else:
                target_rel_vz = -max(cfg.touchdown_speed_mps, v_desc)
                phase = "mpc_tracking"

        # Discrete LQR feedback on relative vertical velocity error + deck heave acceleration preview
        vz_err = target_rel_vz - rel_vz
        cand_int = float(np.clip(self._vz_integral + vz_err * p.dt_s, -3.5, 3.5))
        heave_ff = (
            float(np.clip(self._pad_accel_est[2], -1.5, 1.5)) if rel_alt < 12.0 else 0.0
        )
        k_vz = max(1.8, float(self._k_z_base[1]))
        az_base = gravity + heave_ff + k_vz * vz_err
        az_req = az_base + 0.30 * cand_int
        min_az = 0.1 * gravity
        if not (
            (az_req > 0.92 * max_accel and vz_err > 0)
            or (az_req < min_az and vz_err < 0)
        ):
            self._vz_integral = cand_int
        az_cmd = max(min_az, az_base + 0.30 * self._vz_integral)

        # --- Lateral Receding-Horizon LQR/MPC with Moving Pad Preview & Wind FF ---
        if "drag_world_n" in phys and phys["drag_world_n"] is not None:
            drag_accel_xy = (
                np.asarray(phys["drag_world_n"], dtype=np.float64)[:2] / mass_kg
            )
        else:
            v_air = vel - wind
            v_air_mag = float(np.linalg.norm(v_air))
            if v_air_mag > 0.25:
                q_pa = q_kpa * 1000.0
                if q_pa <= 1e-6:
                    q_pa = 0.5 * p.air_density_kgm3 * v_air_mag * v_air_mag
                drag_accel_xy = -(q_pa * p.lateral_drag_area_m2 * 0.35 / mass_kg) * (
                    v_air[:2] / v_air_mag
                )
            else:
                drag_accel_xy = np.zeros(2, dtype=np.float64)

        wind_ff_xy = -cfg.wind_ff_gain * drag_accel_xy
        ff_norm = float(np.linalg.norm(wind_ff_xy))
        if ff_norm > cfg.max_wind_ff_accel_mps2:
            wind_ff_xy = wind_ff_xy * (cfg.max_wind_ff_accel_mps2 / ff_norm)

        # Scale finite-horizon LQR gains with gravity to maintain constant attitude
        # timescale separation across Earth, Mars, and Moon.
        g_ratio = min(1.5, max(0.15, gravity / 9.80665))
        kd_lqr_ratio = float(self._k_xy_base[0]) / max(0.2, float(self._k_xy_base[1]))
        eff_xy_kp = min(0.32, max(0.18, 0.55 * kd_lqr_ratio)) * max(
            0.55, math.sqrt(g_ratio)
        )
        eff_xy_kd = min(1.15, max(0.75, 0.52 * float(self._k_xy_base[1]))) * max(
            0.25, g_ratio
        )

        # Predict moving pad offset slightly ahead (0.35 s preview)
        pad_preview_xy = 0.35 * pad_vel[:2]
        err_pos_xy = rel_pos_xy - pad_preview_xy
        lat_speed_cap = min(
            8.0, max(1.0, 0.28 * rel_alt + 0.6) * max(0.55, math.sqrt(g_ratio))
        )
        v_xy_des = -eff_xy_kp * err_pos_xy
        v_xy_norm = float(np.linalg.norm(v_xy_des))
        if v_xy_norm > lat_speed_cap:
            v_xy_des = v_xy_des * (lat_speed_cap / v_xy_norm)
        a_xy_cmd = (
            eff_xy_kd * (v_xy_des - rel_vel_xy)
            + wind_ff_xy
            + (0.5 * self._pad_accel_est[:2] if rel_alt < 12.0 else 0.0)
        )

        # Tight upright cone near deck (with gentle deck-normal alignment on rolling drone ship)
        base_max_tilt = math.radians(
            min(cfg.max_tilt_deg, 15.0) if low_g_regime else cfg.max_tilt_deg
        )
        if rel_alt < 4.0 and horiz_dist < 2.2 and horiz_speed < 0.50:
            alpha = float(np.clip(rel_alt / 4.0, 0.0, 1.0))
            max_tilt = math.radians(cfg.touchdown_max_tilt_deg) + alpha * (
                base_max_tilt - math.radians(cfg.touchdown_max_tilt_deg)
            )
        elif rel_alt < 1.2:
            max_tilt = min(base_max_tilt, math.radians(4.5))
        else:
            max_tilt = base_max_tilt

        az_ref = max(az_cmd, gravity)
        max_lat_accel = az_ref * math.tan(max_tilt)
        a_xy_norm = float(np.linalg.norm(a_xy_cmd))
        if a_xy_norm > max_lat_accel and a_xy_norm > 1e-9:
            a_xy_cmd = a_xy_cmd * (max_lat_accel / a_xy_norm)

        accel_des_world = np.array([a_xy_cmd[0], a_xy_cmd[1], az_ref], dtype=np.float64)
        u_des_world = accel_des_world / max(
            1e-6, float(np.linalg.norm(accel_des_world))
        )

        # Gently bias attitude toward moving drone-ship deck normal right before touchdown
        if rel_alt < cfg.deck_align_alt_m and horiz_dist < 2.0 and horiz_speed < 0.6:
            try:
                deck_normal = _quat_to_rotmat(pad_quat)[:, 2]
                deck_tilt = math.acos(float(np.clip(deck_normal[2], -1.0, 1.0)))
                if deck_tilt > 1e-4 and deck_tilt <= math.radians(
                    cfg.deck_align_max_deg + 2.0
                ):
                    w_align = 0.45 * (1.0 - rel_alt / cfg.deck_align_alt_m)
                    u_des_world = (1.0 - w_align) * u_des_world + w_align * deck_normal
                    u_des_world /= max(1e-6, float(np.linalg.norm(u_des_world)))
            except ValueError:
                pass

        # --- Thrust Allocation ---
        cos_z = max(0.5, float(body_z_world[2]))
        thrust_des = mass_kg * max(
            math.hypot(a_xy_cmd[0], a_xy_cmd[1], az_cmd), az_cmd / cos_z
        )
        min_engine_thrust = p.min_throttle * eff_max_thrust_n

        if fuel_frac <= 1e-6:
            thrust_cmd_n = 0.0
            throttle_cmd = -1.0
        elif low_g_regime:
            if self._pulse_engine_on:
                if (
                    rel_vz > target_rel_vz + 0.08
                    and thrust_des < 0.85 * min_engine_thrust
                    and not (rel_alt < 1.5 and rel_vz < -0.65)
                ):
                    self._pulse_engine_on = False
            else:
                if (
                    rel_vz < target_rel_vz - 0.08
                    or thrust_des > 0.95 * min_engine_thrust
                    or (rel_alt < 2.5 and rel_vz < -0.58)
                ):
                    self._pulse_engine_on = True

            if not self._pulse_engine_on:
                thrust_cmd_n = 0.0
                throttle_cmd = -1.0
            else:
                thrust_cmd_n = float(
                    np.clip(thrust_des, min_engine_thrust, eff_max_thrust_n)
                )
                throttle_cmd = _map_thrust_to_throttle_cmd(
                    thrust_cmd_n, eff_max_thrust_n, p.min_throttle, allow_cutoff=False
                )
        else:
            thrust_cmd_n = float(
                np.clip(thrust_des, min_engine_thrust, eff_max_thrust_n)
            )
            throttle_cmd = _map_thrust_to_throttle_cmd(
                thrust_cmd_n, eff_max_thrust_n, p.min_throttle, allow_cutoff=False
            )

        # --- Inner Cascaded Attitude + Slosh & Engine-Out Torque Compensation ---
        u_des_body = rot_w2b @ u_des_world
        sin_err = math.hypot(float(u_des_body[0]), float(u_des_body[1]))
        err_angle = math.atan2(sin_err, float(u_des_body[2]))
        scale = (err_angle / sin_err) if sin_err > 1e-6 else 1.0
        e_xy = np.array(
            [-float(u_des_body[1]) * scale, float(u_des_body[0]) * scale],
            dtype=np.float64,
        )

        omega_des_xy = cfg.att_kp * e_xy
        omega_des_norm = float(np.linalg.norm(omega_des_xy))
        if omega_des_norm > cfg.max_slew_rate_radps:
            omega_des_xy = omega_des_xy * (cfg.max_slew_rate_radps / omega_des_norm)

        t_eff = max(thrust_cmd_n, 0.25 * eff_max_thrust_n)
        alpha_max = (lever_arm_m * t_eff * math.sin(p.max_gimbal_rad)) / i_xy
        rate_kd = min(cfg.att_rate_kd, max(1.2, 2.3 * math.sqrt(max(0.1, alpha_max))))
        alpha_xy = rate_kd * (omega_des_xy - omega_b[:2])

        # Desired net body torque minus estimated unmodeled torque disturbance (engine-out / slosh)
        # plus direct feedforward cancellation of lateral CoM slosh lever arm
        tau_fb_x = i_xy * float(alpha_xy[0])
        tau_fb_y = i_xy * float(alpha_xy[1])
        tau_slosh_comp_x = cfg.slosh_ff_gain * float(slosh_xy[1]) * t_eff
        tau_slosh_comp_y = -cfg.slosh_ff_gain * float(slosh_xy[0]) * t_eff

        # Only apply disturbance observer compensation strongly during engine-out
        # or large persistent torque biases (> 800 N*m), keeping nominal flight crisp.
        obs_weight = 0.55 if active_frac < 0.99 else 0.20
        tau_x_des = (
            tau_fb_x
            + tau_slosh_comp_x
            - obs_weight * float(self._torque_dist_est_xy[0])
        )
        tau_y_des = (
            tau_fb_y
            + tau_slosh_comp_y
            - obs_weight * float(self._torque_dist_est_xy[1])
        )

        # Track nominal commanded TVC torque for the disturbance observer next step
        denom = lever_arm_m * t_eff
        sin_pitch = float(np.clip(tau_y_des / denom, -0.99, 0.99))
        sin_yaw = float(np.clip(tau_x_des / denom, -0.99, 0.99))
        pitch_rad = math.asin(sin_pitch)
        yaw_rad = math.asin(sin_yaw)
        pitch_cmd = float(
            np.clip(
                (pitch_rad - cfg.gimbal_rate_damping * float(gimbal_now[0]))
                / max(1e-4, p.max_gimbal_rad),
                -1.0,
                1.0,
            )
        )
        yaw_cmd = float(
            np.clip(
                (yaw_rad - cfg.gimbal_rate_damping * float(gimbal_now[1]))
                / max(1e-4, p.max_gimbal_rad),
                -1.0,
                1.0,
            )
        )

        # Store realized predicted TVC torque (using actual current thrust)
        self._prev_cmd_torque_xy = np.array(
            [
                lever_arm_m * thrust_cmd_n * math.sin(yaw_cmd * p.max_gimbal_rad),
                lever_arm_m * thrust_cmd_n * math.sin(pitch_cmd * p.max_gimbal_rad),
            ],
            dtype=np.float64,
        )

        rcs_roll = float(np.clip(-cfg.roll_kd * float(omega_b[2]), -1.0, 1.0))
        action = np.clip(
            [throttle_cmd, pitch_cmd, yaw_cmd, rcs_roll], -1.0, 1.0
        ).astype(np.float32)

        self.last_diagnostics = {
            "phase": phase,
            "mass_kg": mass_kg,
            "gravity_mps2": gravity,
            "active_engine_frac": active_frac,
            "slosh_xy_m": slosh_xy.tolist(),
            "torque_dist_est_nm": self._torque_dist_est_xy.tolist(),
            "desired_thrust_n": thrust_cmd_n,
            "pad_pos_m": pad_pos.tolist(),
            "pad_vel_mps": pad_vel.tolist(),
        }
        return action

    def __call__(
        self,
        observation: np.ndarray,
        info: dict[str, Any] | None = None,
    ) -> np.ndarray:
        """Callable policy interface matching APOGEE evaluation and server contracts."""
        return self.compute_action(observation, info=info)


def divert_alt_threshold(divert_buffer: float) -> float:
    return divert_buffer + 3.0
