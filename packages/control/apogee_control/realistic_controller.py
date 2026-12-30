"""Physics-aware realistic guidance and TVC/RCS autopilot for APOGEE Mk-II.

Accounts for:
- Live vehicle mass from propellant depletion (or telemetry info)
- Shifting Center of Mass -> nozzle lever arm (gain-scheduled TVC torque allocation)
- Planetary gravity (Earth, Mars, Moon, or custom g) including low-g throttle pulsing
- 3D wind and lateral aerodynamic drag feedforward compensation
- Rate-limited cascaded attitude -> angular-rate -> TVC gimbal allocation
- Smooth braking-constrained vertical glideslope and upright soft touchdown
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np

OBS_DIM = 22
ACTION_DIM = 4

# Observation vector indices for Apogee/RealisticRocketLanding-v1.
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


def _find_repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "configs" / "realistic.json").exists():
            return parent
    return here.parents[3]


def load_realistic_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the realistic JSON configuration file."""
    cfg_path = (
        _find_repo_root() / "configs" / "realistic.json" if path is None else Path(path)
    )
    return json.loads(cfg_path.read_text(encoding="utf-8"))


def quat_to_rotmat(quat_wxyz: np.ndarray) -> np.ndarray:
    """Convert unit quaternion [w, x, y, z] to a 3x3 body-to-world rotation matrix."""
    q = np.asarray(quat_wxyz, dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if not math.isfinite(norm) or norm < 1e-8:
        raise ValueError("quaternion must be finite and non-zero")
    w, x, y, z = q / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def tilt_angle_rad(quat_wxyz: np.ndarray) -> float:
    """Angle in radians between rocket body +Z axis and world +Z up."""
    rot = quat_to_rotmat(quat_wxyz)
    cos_tilt = float(np.clip(rot[2, 2], -1.0, 1.0))
    return math.acos(cos_tilt)


def estimate_transverse_inertia(
    mass_kg: float,
    hull_length_m: float,
    hull_radius_m: float,
    com_z_m: float = 0.0,
) -> float:
    """Estimate principal transverse inertia I_xx ~= I_yy for a cylindrical booster."""
    m = max(1.0, float(mass_kg))
    i_cyl = m * (hull_length_m**2 / 12.0 + hull_radius_m**2 / 4.0)
    return max(10.0, i_cyl * 0.92 + m * (com_z_m**2) * 0.25)


def map_thrust_to_throttle_cmd(
    thrust_n: float,
    max_thrust_n: float,
    min_throttle: float = 0.2,
    *,
    allow_cutoff: bool = True,
    cutoff_u: float = 0.02,
) -> float:
    """Invert apogee_physics.PropulsionModel's affine throttle curve to [-1, 1].

    PropulsionModel maps u = 0.5 * (cmd + 1):
      - u <= cutoff_u -> engine cutoff (0 thrust)
      - u > cutoff_u  -> min_throttle + (1 - min_throttle) * (u - cutoff_u) / (1 - cutoff_u)
    """
    max_t = max(1.0, float(max_thrust_n))
    min_th = float(np.clip(min_throttle, 0.0, 0.99))
    frac = float(np.clip(thrust_n / max_t, 0.0, 1.0))
    if allow_cutoff and frac < 0.5 * min_th:
        return -1.0
    frac = max(frac, min_th)
    span = max(1e-6, 1.0 - min_th)
    u = cutoff_u + (1.0 - cutoff_u) * ((frac - min_th) / span)
    # Keep strictly above cutoff_u when engine is commanded ON.
    u = float(np.clip(max(u, cutoff_u + 1e-4), 0.0, 1.0))
    return float(np.clip(2.0 * u - 1.0, -1.0, 1.0))


@dataclass(frozen=True)
class VehicleControllerParams:
    """Physical and actuator parameters known to the flight controller."""

    dry_mass_kg: float = 1850.0
    max_propellant_kg: float = 1800.0
    max_thrust_n: float = 75000.0
    min_throttle: float = 0.20
    max_gimbal_rad: float = math.radians(10.0)
    nozzle_z_m: float = -6.75
    foot_z_m: float = -7.2
    hull_length_m: float = 12.0
    hull_radius_m: float = 0.6
    gravity_mps2: float = 9.80665
    planet_radius_m: float = 6_371_000.0
    lateral_drag_area_m2: float = 11.0
    air_density_kgm3: float = 1.225
    pad_radius_m: float = 6.0
    dt_s: float = 0.02
    ang_vel_in_body_frame: bool = False
    # Exact sign convention of apogee_physics.PropulsionModel:
    # - action[1] > 0 -> thrust_body_x < 0 -> +tau_y around body +Y (nose toward +X)
    # - action[2] > 0 -> thrust_body_y > 0 -> +tau_x around body +X (nose toward -Y)
    # - action[3] > 0 -> +tau_z around body +Z
    pitch_torque_sign: float = 1.0
    yaw_torque_sign: float = 1.0
    rcs_roll_sign: float = 1.0


@dataclass(frozen=True)
class AutopilotGains:
    """Tunable gains and phase thresholds for the realistic landing autopilot."""

    glideslope_kp: float = 0.28
    max_descent_speed_mps: float = 16.0
    max_ascent_speed_mps: float = 4.0
    braking_margin: float = 0.42
    flare_alt_m: float = 4.5
    touchdown_speed_mps: float = 0.55
    vz_kp: float = 2.0
    vz_ki: float = 0.25
    vz_kd: float = 0.08
    vz_integral_limit: float = 3.5
    cutoff_alt_m: float = 0.03
    cutoff_vz_mps: float = 0.65
    cutoff_vxy_mps: float = 0.65
    cutoff_tilt_rad: float = math.radians(6.5)

    # Outer horizontal position/velocity loop (timescale-separated from attitude).
    xy_kp: float = 0.25
    xy_kd: float = 0.85
    max_lateral_speed_mps: float = 8.0
    lateral_divert_alt_gain: float = 1.25
    max_tilt_rad: float = math.radians(18.0)
    touchdown_max_tilt_rad: float = math.radians(2.2)
    tilt_tighten_alt_m: float = 4.0
    wind_ff_gain: float = 0.85
    max_wind_ff_accel_mps2: float = 3.5

    # Inner cascaded attitude -> angular-rate -> TVC torque loop.
    att_kp: float = 1.65
    att_rate_kd: float = 2.6
    max_slew_rate_radps: float = 0.42
    roll_kd: float = 2.5
    min_airborne_thrust_frac: float = 0.20
    gimbal_rate_damping: float = 0.05

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AutopilotGains:
        """Build gains from a JSON-friendly dictionary (handles *_deg keys)."""
        kwargs: dict[str, Any] = {}
        valid = {f.name for f in fields(cls)}
        for key, value in data.items():
            if key == "max_tilt_deg":
                kwargs["max_tilt_rad"] = math.radians(float(value))
            elif key == "touchdown_max_tilt_deg":
                kwargs["touchdown_max_tilt_rad"] = math.radians(float(value))
            elif key == "cutoff_tilt_deg":
                kwargs["cutoff_tilt_rad"] = math.radians(float(value))
            elif key in valid:
                kwargs[key] = float(value)
        return cls(**kwargs)


class RealisticAutopilot:
    """Physics-aware TVC/RCS vertical-landing autopilot for 22-dim realistic obs."""

    def __init__(
        self,
        params: VehicleControllerParams | None = None,
        gains: AutopilotGains | None = None,
    ) -> None:
        self.params = params if params is not None else VehicleControllerParams()
        self.gains = gains if gains is not None else AutopilotGains()
        self._vz_integral = 0.0
        self._last_vz: float | None = None
        self._touchdown_latched = False
        self._pulse_engine_on = True
        self.last_diagnostics: dict[str, Any] = {}

    @classmethod
    def from_config(cls, config: dict[str, Any] | None = None) -> RealisticAutopilot:
        """Construct an autopilot from a realistic config dict (or default file)."""
        cfg = load_realistic_config() if config is None else config
        sim = cfg.get("simulation", {})
        env_cfg = cfg.get("environment_defaults", {})
        dt_s = float(sim.get("physics_dt_s", 0.005)) * int(
            sim.get("control_substeps", 4)
        )
        gravity = float(env_cfg.get("gravity_mps2", 9.80665))
        params = VehicleControllerParams(gravity_mps2=gravity, dt_s=dt_s)
        gains = AutopilotGains.from_dict(cfg.get("autopilot", {}))
        return cls(params=params, gains=gains)

    @classmethod
    def from_env(
        cls, env: Any, gains: AutopilotGains | None = None
    ) -> RealisticAutopilot:
        """Extract exact vehicle and planetary parameters from a live Gymnasium env."""
        raw = getattr(env, "unwrapped", env)
        vehicle = getattr(raw, "vehicle_spec", getattr(raw, "vehicle", None))
        atmosphere = getattr(raw, "atmosphere", None)
        propulsion = getattr(raw, "propulsion", None)

        dry_mass = float(getattr(vehicle, "dry_mass_kg", 1850.0))
        max_prop = float(getattr(vehicle, "max_propellant_kg", 1800.0))
        max_thrust = float(
            getattr(
                propulsion,
                "max_thrust_n",
                getattr(vehicle, "max_thrust_n", 75000.0),
            )
        )
        min_throttle = float(
            getattr(
                propulsion,
                "min_throttle",
                getattr(vehicle, "min_throttle", 0.20),
            )
        )
        max_gimbal = float(
            getattr(
                propulsion,
                "max_gimbal_rad",
                getattr(vehicle, "max_gimbal_rad", math.radians(10.0)),
            )
        )
        nozzle_z = float(getattr(vehicle, "nozzle_z_m", -6.75))
        foot_z = float(getattr(vehicle, "foot_z_m", -7.2))
        hull_len = float(getattr(vehicle, "hull_length_m", 12.0))
        hull_rad = float(getattr(vehicle, "hull_radius_m", 0.6))

        planet = getattr(atmosphere, "planet", None)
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
        planet_radius = float(getattr(planet, "radius_m", 6_371_000.0))
        air_density = float(getattr(planet, "sea_level_density_kgm3", 1.225))
        pad_radius = float(getattr(raw, "pad_radius_m", 6.0))

        model = getattr(raw, "model", None)
        phys_dt = float(
            getattr(getattr(model, "opt", None), "timestep", 0.005)
            if model is not None
            else 0.005
        )
        substeps = int(getattr(raw, "control_substeps", 4))
        dt_s = max(1e-4, phys_dt * substeps)

        params = VehicleControllerParams(
            dry_mass_kg=dry_mass,
            max_propellant_kg=max_prop,
            max_thrust_n=max_thrust,
            min_throttle=min_throttle,
            max_gimbal_rad=max_gimbal,
            nozzle_z_m=nozzle_z,
            foot_z_m=foot_z,
            hull_length_m=hull_len,
            hull_radius_m=hull_rad,
            gravity_mps2=gravity,
            planet_radius_m=planet_radius,
            air_density_kgm3=air_density,
            pad_radius_m=pad_radius,
            dt_s=dt_s,
        )
        return cls(params=params, gains=gains)

    def reset(self) -> None:
        """Reset stateful integrators and latches between episodes."""
        self._vz_integral = 0.0
        self._last_vz = None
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
        g = self.gains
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

        rot_b2w = quat_to_rotmat(quat)
        rot_w2b = rot_b2w.T
        body_z_world = rot_b2w[:, 2]
        tilt = math.acos(float(np.clip(body_z_world[2], -1.0, 1.0)))
        omega_b = ang_vel if p.ang_vel_in_body_frame else (rot_w2b @ ang_vel)

        # Live vehicle mass, gravity, inertia, and CoM->nozzle lever arm.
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
            i_xy = estimate_transverse_inertia(
                mass_kg, p.hull_length_m, p.hull_radius_m, com_z
            )

        com_body = (
            np.asarray(phys["com_body_m"], dtype=np.float64)
            if "com_body_m" in phys and phys["com_body_m"] is not None
            else np.array([0.0, 0.0, com_z], dtype=np.float64)
        )
        lever_arm_m = max(0.5, float(com_body[2]) - p.nozzle_z_m)

        # Support multi-engine cluster health scaling and moving pad targets.
        engine_health = phys.get("engine_health")
        if isinstance(engine_health, (list, tuple)) and len(engine_health) > 0:
            active_frac = max(
                0.15, sum(1 for h in engine_health if bool(h)) / len(engine_health)
            )
        else:
            active_frac = 1.0
        eff_max_thrust_n = p.max_thrust_n * active_frac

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

        pos_xy = pos[:2] - pad_pos[:2]
        vel_xy = vel[:2] - pad_vel[:2]
        horiz_dist = float(np.linalg.norm(pos_xy))
        horiz_speed = float(np.linalg.norm(vel_xy))
        vz = float(vel[2] - pad_vel[2])

        # Touchdown cutoff latch for clean contact stabilization on pad.
        ground_contact_n = float(phys.get("ground_contact_n", 0.0) or 0.0)
        on_pad = (
            (alt_agl <= g.cutoff_alt_m or ground_contact_n > 0.05 * mass_kg * gravity)
            and horiz_dist <= p.pad_radius_m
            and abs(vz) <= g.cutoff_vz_mps
            and horiz_speed <= g.cutoff_vxy_mps
            and tilt <= g.cutoff_tilt_rad
        )
        if on_pad:
            self._touchdown_latched = True
        elif alt_agl > 1.2:
            self._touchdown_latched = False

        if self._touchdown_latched:
            rcs_roll = float(
                np.clip(-g.roll_kd * omega_b[2] * p.rcs_roll_sign, -1.0, 1.0)
            )
            self.last_diagnostics = {
                "phase": "touchdown_cutoff",
                "mass_kg": mass_kg,
                "lever_arm_m": lever_arm_m,
                "tilt_rad": tilt,
                "desired_thrust_n": 0.0,
                "target_vz": 0.0,
            }
            return np.array([-1.0, 0.0, 0.0, rcs_roll], dtype=np.float32)

        # --- Vertical Glideslope & Kinematic Braking Envelope ---
        max_accel = eff_max_thrust_n / mass_kg
        min_engine_accel = p.min_throttle * max_accel
        low_g_regime = min_engine_accel > 0.92 * gravity
        net_brake_accel = max(0.5, 0.82 * max_accel - gravity)
        h_pos = max(0.0, alt_agl)

        # Keep an altitude buffer while canceling significant lateral offset/speed.
        lat_urgency = max(0.0, horiz_dist - 0.8) + 0.5 * max(0.0, horiz_speed - 0.6)
        divert_buffer = (
            0.0 if low_g_regime else min(14.0, g.lateral_divert_alt_gain * lat_urgency)
        )
        effective_alt = max(0.0, h_pos - divert_buffer)

        # Scale glideslope gently on lower-gravity bodies so lateral correction
        # has ample time during pulsed descent.
        grav_scale = min(1.0, max(0.32, math.sqrt(gravity / 9.80665)))
        eff_glide_kp = g.glideslope_kp * grav_scale

        if h_pos <= g.flare_alt_m and divert_buffer < 0.6:
            flare_frac = float(np.clip(h_pos / max(0.5, g.flare_alt_m), 0.0, 1.0))
            flare_top = max(g.touchdown_speed_mps, eff_glide_kp * g.flare_alt_m)
            target_vz = -(
                g.touchdown_speed_mps + flare_frac * (flare_top - g.touchdown_speed_mps)
            )
            phase = "flare"
        else:
            v_brake = math.sqrt(
                2.0 * g.braking_margin * net_brake_accel * effective_alt
            )
            v_glide = eff_glide_kp * effective_alt + g.touchdown_speed_mps
            v_desc = min(g.max_descent_speed_mps, v_brake, v_glide)
            if divert_buffer >= 0.6 and h_pos < divert_buffer + 3.0:
                target_vz = float(
                    np.clip(
                        0.6 * (divert_buffer + 1.5 - h_pos),
                        -1.2,
                        g.max_ascent_speed_mps,
                    )
                )
                phase = "divert"
            else:
                target_vz = -max(g.touchdown_speed_mps, v_desc)
                phase = "descent"

        vz_err = target_vz - vz
        vz_deriv = 0.0 if self._last_vz is None else (vz - self._last_vz) / p.dt_s
        self._last_vz = vz

        cand_int = float(
            np.clip(
                self._vz_integral + vz_err * p.dt_s,
                -g.vz_integral_limit,
                g.vz_integral_limit,
            )
        )
        az_base = gravity + g.vz_kp * vz_err - g.vz_kd * vz_deriv
        az_req = az_base + g.vz_ki * cand_int
        min_az = 0.1 * gravity
        if not (
            (az_req > 0.92 * max_accel and vz_err > 0)
            or (az_req < min_az and vz_err < 0)
        ):
            self._vz_integral = cand_int
        az_cmd = max(min_az, az_base + g.vz_ki * self._vz_integral)

        # --- Horizontal Position/Velocity Guidance & Wind/Drag Feedforward ---
        # Scale lateral gains with gravity so tilt-per-velocity gain (kd / g) keeps
        # constant timescale separation against the attitude loop on Earth, Mars, and Moon.
        g_ratio = min(1.5, max(0.15, gravity / 9.80665))
        lat_speed_cap = min(
            g.max_lateral_speed_mps,
            max(1.0, 0.28 * h_pos + 0.6) * max(0.55, math.sqrt(g_ratio)),
        )
        eff_xy_kp = g.xy_kp * max(0.55, math.sqrt(g_ratio))
        eff_xy_kd = g.xy_kd * max(0.25, g_ratio)
        v_xy_cmd = -eff_xy_kp * pos_xy
        v_xy_norm = float(np.linalg.norm(v_xy_cmd))
        if v_xy_norm > lat_speed_cap:
            v_xy_cmd = v_xy_cmd * (lat_speed_cap / v_xy_norm)

        # Aerodynamic drag / crosswind feedforward compensation.
        if "drag_world_n" in phys and phys["drag_world_n"] is not None:
            drag_xy = np.asarray(phys["drag_world_n"], dtype=np.float64)[:2]
            drag_accel_xy = drag_xy / mass_kg
        else:
            v_rel = vel - wind
            v_rel_mag = float(np.linalg.norm(v_rel))
            if v_rel_mag > 0.25:
                q_pa = q_kpa * 1000.0
                if q_pa <= 1e-6:
                    q_pa = 0.5 * p.air_density_kgm3 * v_rel_mag * v_rel_mag
                drag_force_mag = q_pa * p.lateral_drag_area_m2 * 0.35
                drag_accel_xy = -(drag_force_mag / mass_kg) * (v_rel[:2] / v_rel_mag)
            else:
                drag_accel_xy = np.zeros(2, dtype=np.float64)

        wind_ff_xy = -g.wind_ff_gain * drag_accel_xy
        ff_norm = float(np.linalg.norm(wind_ff_xy))
        if ff_norm > g.max_wind_ff_accel_mps2:
            wind_ff_xy = wind_ff_xy * (g.max_wind_ff_accel_mps2 / ff_norm)

        a_xy_cmd = eff_xy_kd * (v_xy_cmd - vel_xy) + wind_ff_xy

        # Progressively tighten allowed tilt near the ground for upright touchdown.
        base_max_tilt = (
            min(g.max_tilt_rad, math.radians(15.0)) if low_g_regime else g.max_tilt_rad
        )
        if h_pos < g.tilt_tighten_alt_m and horiz_dist < 2.2 and horiz_speed < 0.45:
            alpha = float(np.clip(h_pos / max(0.5, g.tilt_tighten_alt_m), 0.0, 1.0))
            max_tilt = g.touchdown_max_tilt_rad + alpha * (
                base_max_tilt - g.touchdown_max_tilt_rad
            )
        elif h_pos < 1.2:
            max_tilt = min(base_max_tilt, math.radians(4.5))
        else:
            max_tilt = base_max_tilt

        # Reference vertical thrust acceleration for computing desired tilt angle.
        az_ref = max(az_cmd, gravity)
        max_lat_accel = az_ref * math.tan(max_tilt)
        a_xy_norm = float(np.linalg.norm(a_xy_cmd))
        if a_xy_norm > max_lat_accel and a_xy_norm > 1e-9:
            a_xy_cmd = a_xy_cmd * (max_lat_accel / a_xy_norm)

        accel_des_world = np.array([a_xy_cmd[0], a_xy_cmd[1], az_ref], dtype=np.float64)
        accel_mag = float(np.linalg.norm(accel_des_world))
        u_des_world = accel_des_world / max(1e-6, accel_mag)

        # --- Thrust Allocation (with Low-Gravity Pulsed Descent Handling) ---
        cos_z = max(0.5, float(body_z_world[2]))
        thrust_des = mass_kg * max(
            math.hypot(a_xy_cmd[0], a_xy_cmd[1], az_cmd), az_cmd / cos_z
        )
        min_engine_thrust = p.min_throttle * eff_max_thrust_n

        # On low-gravity worlds (Moon/Mars), min_throttle * max_thrust can exceed weight.
        # Use tight hysteresis pulsing so average thrust matches gravity cleanly.
        if fuel_frac <= 1e-6:
            thrust_cmd_n = 0.0
            throttle_cmd = -1.0
        elif low_g_regime:
            if self._pulse_engine_on:
                if (
                    vz > target_vz + 0.08
                    and thrust_des < 0.85 * min_engine_thrust
                    and not (h_pos < 1.5 and vz < -0.65)
                ):
                    self._pulse_engine_on = False
            else:
                if (
                    vz < target_vz - 0.08
                    or thrust_des > 0.95 * min_engine_thrust
                    or (h_pos < 2.5 and vz < -0.58)
                ):
                    self._pulse_engine_on = True

            if not self._pulse_engine_on:
                thrust_cmd_n = 0.0
                throttle_cmd = -1.0
            else:
                thrust_cmd_n = float(
                    np.clip(thrust_des, min_engine_thrust, eff_max_thrust_n)
                )
                throttle_cmd = map_thrust_to_throttle_cmd(
                    thrust_cmd_n,
                    eff_max_thrust_n,
                    p.min_throttle,
                    allow_cutoff=False,
                )
        else:
            min_airborne_thrust = (
                max(p.min_throttle, g.min_airborne_thrust_frac) * eff_max_thrust_n
            )
            thrust_cmd_n = float(
                np.clip(thrust_des, min_airborne_thrust, eff_max_thrust_n)
            )
            throttle_cmd = map_thrust_to_throttle_cmd(
                thrust_cmd_n,
                eff_max_thrust_n,
                p.min_throttle,
                allow_cutoff=False,
            )

        # --- Inner Cascaded Attitude -> Angular-Rate -> TVC Gimbal Controller ---
        u_des_body = rot_w2b @ u_des_world
        # Exact axis-angle attitude error rotating body +Z [0, 0, 1] -> u_des_body.
        sin_err = math.hypot(float(u_des_body[0]), float(u_des_body[1]))
        err_angle = math.atan2(sin_err, float(u_des_body[2]))
        scale = (err_angle / sin_err) if sin_err > 1e-6 else 1.0
        e_xy = np.array(
            [-float(u_des_body[1]) * scale, float(u_des_body[0]) * scale],
            dtype=np.float64,
        )

        # Rate-limited desired body angular velocity prevents gimbal saturation overshoot.
        omega_des_xy = g.att_kp * e_xy
        omega_des_norm = float(np.linalg.norm(omega_des_xy))
        if omega_des_norm > g.max_slew_rate_radps:
            omega_des_xy = omega_des_xy * (g.max_slew_rate_radps / omega_des_norm)

        # Scale rate loop gain gently with available physical torque authority.
        t_eff = max(thrust_cmd_n, 0.25 * eff_max_thrust_n)
        alpha_max = (lever_arm_m * t_eff * math.sin(p.max_gimbal_rad)) / i_xy
        rate_kd = min(g.att_rate_kd, max(1.2, 2.2 * math.sqrt(max(0.1, alpha_max))))
        alpha_xy = rate_kd * (omega_des_xy - omega_b[:2])

        tau_x_des = i_xy * float(alpha_xy[0]) + float(com_body[1]) * t_eff
        tau_y_des = i_xy * float(alpha_xy[1]) - float(com_body[0]) * t_eff

        # Keep TVC gimbal aligned even during brief low-g throttle pulses so tail-off
        # thrust continues damping attitude rather than snapping the nozzle to zero.
        denom = lever_arm_m * t_eff
        sin_pitch = float(np.clip(p.pitch_torque_sign * tau_y_des / denom, -0.99, 0.99))
        sin_yaw = float(np.clip(p.yaw_torque_sign * tau_x_des / denom, -0.99, 0.99))
        pitch_rad = math.asin(sin_pitch)
        yaw_rad = math.asin(sin_yaw)
        pitch_cmd = (pitch_rad - g.gimbal_rate_damping * float(gimbal_now[0])) / max(
            1e-4, p.max_gimbal_rad
        )
        yaw_cmd = (yaw_rad - g.gimbal_rate_damping * float(gimbal_now[1])) / max(
            1e-4, p.max_gimbal_rad
        )

        # Cold-gas RCS arrests axial roll rate around body Z.
        rcs_roll = float(
            np.clip(-g.roll_kd * float(omega_b[2]) * p.rcs_roll_sign, -1.0, 1.0)
        )

        action = np.clip(
            [throttle_cmd, pitch_cmd, yaw_cmd, rcs_roll], -1.0, 1.0
        ).astype(np.float32)

        self.last_diagnostics = {
            "phase": phase,
            "mass_kg": mass_kg,
            "gravity_mps2": gravity,
            "lever_arm_m": lever_arm_m,
            "i_xy_kgm2": i_xy,
            "tilt_rad": tilt,
            "target_vz": target_vz,
            "desired_thrust_n": thrust_cmd_n,
            "desired_accel_world": accel_des_world.tolist(),
        }
        return action

    def __call__(
        self,
        observation: np.ndarray,
        info: dict[str, Any] | None = None,
    ) -> np.ndarray:
        """Callable policy interface matching APOGEE evaluation/training contracts."""
        return self.compute_action(observation, info=info)
