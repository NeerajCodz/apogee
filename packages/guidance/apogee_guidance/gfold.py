"""G-FOLD minimum-fuel powered-descent trajectory optimizer and real-time guidance.

Solves free-final-time, fuel-optimal 3D powered-descent trajectories subject to:
- Thrust magnitude bounds (min_throttle * T_max <= ||T(t)|| <= T_max)
- Maximum tilt pointing cone (T(t) . e_z >= ||T(t)|| cos(theta_max))
- Glide-slope approach corridor (z_agl(t) >= tan(gamma_gs) * ||r_xy(t) - r_pad_xy(t)||)
- Planetary gravity (Earth, Mars, Moon, or custom g0)
- Aerodynamic drag and 3D crosswind feedforward
- Moving landing pad targets (fixed pad or heaving/pitching offshore drone ship)
- Mid-flight engine-out available thrust scaling

Uses an exact terminal-upright polynomial powered-descent guidance (Apollo E-Guidance /
convexified ZEM-ZEV) inner solver wrapped in a free-final-time Tsiolkovsky minimum-fuel
optimizer, plus a real-time closed-loop TVC+RCS tracker.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from apogee_aerodynamics import AtmosphereModel
from apogee_material import VehicleSpec, build_vehicle_spec

OBS_DIM = 22
ACTION_DIM = 4
STANDARD_GRAVITY_MPS2 = 9.80665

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


def _quat_to_rotmat(quat_wxyz: np.ndarray) -> np.ndarray:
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


def _estimate_transverse_inertia(
    mass_kg: float,
    hull_length_m: float,
    hull_radius_m: float,
    com_z_m: float = 0.0,
) -> float:
    m = max(1.0, float(mass_kg))
    i_cyl = m * (hull_length_m**2 / 12.0 + hull_radius_m**2 / 4.0)
    return max(10.0, i_cyl * 0.92 + m * (com_z_m**2) * 0.25)


def _map_thrust_to_throttle_cmd(
    thrust_n: float,
    max_thrust_n: float,
    min_throttle: float = 0.20,
    *,
    allow_cutoff: bool = True,
    cutoff_u: float = 0.02,
) -> float:
    max_t = max(1.0, float(max_thrust_n))
    min_th = float(np.clip(min_throttle, 0.0, 0.99))
    frac = float(np.clip(thrust_n / max_t, 0.0, 1.0))
    if allow_cutoff and frac < 0.5 * min_th:
        return -1.0
    frac = max(frac, min_th)
    span = max(1e-6, 1.0 - min_th)
    u = cutoff_u + (1.0 - cutoff_u) * ((frac - min_th) / span)
    u = float(np.clip(max(u, cutoff_u + 1e-4), 0.0, 1.0))
    return float(np.clip(2.0 * u - 1.0, -1.0, 1.0))


@dataclass(frozen=True)
class GFOLDVehicleParams:
    """Physical and actuator properties used by G-FOLD planning and guidance."""

    dry_mass_kg: float = 1850.0
    max_propellant_kg: float = 1800.0
    max_thrust_n: float = 75000.0
    min_throttle: float = 0.20
    max_gimbal_rad: float = math.radians(10.0)
    nozzle_z_m: float = -6.75
    foot_z_m: float = -7.2
    hull_length_m: float = 12.0
    hull_radius_m: float = 0.60
    isp_sl_s: float = 282.0
    isp_vac_s: float = 311.0
    gravity_mps2: float = 9.80665
    planet_radius_m: float = 6_371_000.0
    air_density_kgm3: float = 1.225
    lateral_drag_area_m2: float = 11.0
    reference_area_m2: float = math.pi * 0.60 * 0.60
    pad_radius_m: float = 6.0
    dt_s: float = 0.02
    planet_key: str = "earth"

    @classmethod
    def from_vehicle_spec(
        cls,
        spec: VehicleSpec,
        *,
        planet: str = "earth",
        gravity_mps2: float | None = None,
        dt_s: float = 0.02,
    ) -> GFOLDVehicleParams:
        atmo = AtmosphereModel(planet, gravity_override_mps2=gravity_mps2)
        return cls(
            dry_mass_kg=float(spec.dry_mass_kg),
            max_propellant_kg=float(spec.max_propellant_kg),
            max_thrust_n=float(spec.max_thrust_n),
            min_throttle=float(spec.min_throttle),
            max_gimbal_rad=float(spec.max_gimbal_rad),
            nozzle_z_m=float(spec.nozzle_z_m),
            foot_z_m=float(spec.foot_z_m),
            hull_length_m=float(spec.hull_length_m),
            hull_radius_m=float(spec.hull_radius_m),
            isp_sl_s=float(spec.isp_sl_s),
            isp_vac_s=float(spec.isp_vac_s),
            gravity_mps2=float(atmo.gravity_surface_mps2),
            planet_radius_m=float(atmo.planet.radius_m),
            air_density_kgm3=float(atmo.planet.sea_level_density_kgm3),
            lateral_drag_area_m2=float(spec.side_area_m2),
            reference_area_m2=float(spec.reference_area_m2),
            dt_s=float(dt_s),
            planet_key=str(atmo.planet.key),
        )


@dataclass(frozen=True)
class GFOLDConfig:
    """Optimization and closed-loop tracking parameters for G-FOLD guidance."""

    max_tilt_deg: float = 20.0
    touchdown_max_tilt_deg: float = 2.5
    glide_slope_deg: float = 12.0
    touchdown_speed_mps: float = 0.55
    max_descent_speed_mps: float = 22.0
    planning_steps: int = 48
    t_go_min_s: float = 1.5
    t_go_max_s: float = 42.0
    t_go_grid_samples: int = 24
    thrust_headroom_frac: float = 0.94
    flare_alt_m: float = 4.5
    tilt_tighten_alt_m: float = 4.5
    cutoff_alt_m: float = 0.04
    cutoff_vz_mps: float = 0.75
    cutoff_vxy_mps: float = 0.75
    cutoff_tilt_deg: float = 7.0
    wind_ff_gain: float = 0.85
    max_wind_ff_accel_mps2: float = 4.0
    att_kp: float = 1.75
    att_rate_kd: float = 2.7
    max_slew_rate_radps: float = 0.45
    roll_kd: float = 2.5
    gimbal_rate_damping: float = 0.05


def _resolve_vehicle_and_planet(
    vehicle_spec: VehicleSpec | GFOLDVehicleParams | str | dict[str, Any] | None,
    planet: str | float | dict[str, Any] | None,
    *,
    fallback_params: GFOLDVehicleParams,
    gravity_mps2: float | None = None,
) -> tuple[GFOLDVehicleParams, AtmosphereModel]:
    planet_key = fallback_params.planet_key
    grav_override = gravity_mps2
    if isinstance(planet, str) and planet:
        planet_key = planet.lower()
    elif isinstance(planet, (int, float)) and not isinstance(planet, bool):
        grav_override = float(planet)
    elif isinstance(planet, dict):
        if "planet" in planet:
            planet_key = str(planet["planet"]).lower()
        elif "key" in planet:
            planet_key = str(planet["key"]).lower()
        if planet.get("gravity_mps2") is not None:
            grav_override = float(planet["gravity_mps2"])

    atmo = AtmosphereModel(planet_key, gravity_override_mps2=grav_override)

    if isinstance(vehicle_spec, GFOLDVehicleParams):
        params = GFOLDVehicleParams(
            **{
                **vehicle_spec.__dict__,
                "gravity_mps2": float(atmo.gravity_surface_mps2),
                "planet_radius_m": float(atmo.planet.radius_m),
                "air_density_kgm3": float(atmo.planet.sea_level_density_kgm3),
                "planet_key": str(atmo.planet.key),
            }
        )
        return params, atmo

    if isinstance(vehicle_spec, VehicleSpec):
        return (
            GFOLDVehicleParams.from_vehicle_spec(
                vehicle_spec, planet=planet_key, gravity_mps2=grav_override
            ),
            atmo,
        )

    if isinstance(vehicle_spec, str):
        spec = build_vehicle_spec(vehicle_spec)
        return (
            GFOLDVehicleParams.from_vehicle_spec(
                spec, planet=planet_key, gravity_mps2=grav_override
            ),
            atmo,
        )

    if isinstance(vehicle_spec, dict):
        preset = str(vehicle_spec.get("material_preset", "al_li_2195"))
        max_prop = float(vehicle_spec.get("max_propellant_kg", 1800.0))
        max_thrust = vehicle_spec.get("max_thrust_n")
        min_throttle = float(vehicle_spec.get("min_throttle", 0.20))
        spec = build_vehicle_spec(
            preset,
            max_propellant_kg=max_prop,
            max_thrust_n=None if max_thrust is None else float(max_thrust),
            min_throttle=min_throttle,
        )
        return (
            GFOLDVehicleParams.from_vehicle_spec(
                spec, planet=planet_key, gravity_mps2=grav_override
            ),
            atmo,
        )

    params = GFOLDVehicleParams(
        **{
            **fallback_params.__dict__,
            "gravity_mps2": float(atmo.gravity_surface_mps2),
            "planet_radius_m": float(atmo.planet.radius_m),
            "air_density_kgm3": float(atmo.planet.sea_level_density_kgm3),
            "planet_key": str(atmo.planet.key),
        }
    )
    return params, atmo


def _parse_state_and_pad(
    state: dict[str, Any] | np.ndarray,
    target_pad: dict[str, Any] | np.ndarray | list[float] | tuple[float, ...] | None,
    params: GFOLDVehicleParams,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray, np.ndarray]:
    """Parse initial (pos, vel, fuel_frac, wind) and target pad (pos, vel)."""
    if isinstance(state, dict):
        pos = np.asarray(
            state.get(
                "position_m", state.get("pos_m", state.get("pos", [0.0, 0.0, 50.0]))
            ),
            dtype=np.float64,
        )
        vel = np.asarray(
            state.get(
                "velocity_mps", state.get("vel_mps", state.get("vel", [0.0, 0.0, -6.0]))
            ),
            dtype=np.float64,
        )
        if (
            "altitude_agl_m" in state
            and "position_m" not in state
            and "pos_m" not in state
        ):
            pos = np.array(
                [
                    float(state.get("x_m", 0.0)),
                    float(state.get("y_m", 0.0)),
                    float(state["altitude_agl_m"]) - params.foot_z_m,
                ],
                dtype=np.float64,
            )
        if "mass_kg" in state and state["mass_kg"] is not None:
            mass_val = max(params.dry_mass_kg, float(state["mass_kg"]))
            fuel_frac = float(
                np.clip(
                    (mass_val - params.dry_mass_kg)
                    / max(1.0, params.max_propellant_kg),
                    0.0,
                    1.0,
                )
            )
        else:
            fuel_frac = float(
                np.clip(
                    state.get("propellant_fraction", state.get("fuel_fraction", 0.80)),
                    0.0,
                    1.0,
                )
            )
        wind = np.asarray(
            state.get("wind_mps", state.get("wind", [0.0, 0.0, 0.0])),
            dtype=np.float64,
        )
    else:
        arr = np.asarray(state, dtype=np.float64).ravel()
        if arr.size == OBS_DIM:
            pos = arr[_POS].copy()
            vel = arr[_VEL].copy()
            fuel_frac = float(np.clip(arr[_FUEL_FRAC], 0.0, 1.0))
            wind = arr[_WIND].copy()
        elif arr.size >= 6:
            pos = arr[0:3].copy()
            vel = arr[3:6].copy()
            fuel_frac = float(np.clip(arr[6], 0.0, 1.0)) if arr.size >= 7 else 0.80
            wind = np.zeros(3, dtype=np.float64)
        else:
            raise ValueError(
                "state must be a dict, 22-dim observation, or >=6-element vector"
            )

    if pos.shape != (3,) or vel.shape != (3,) or wind.shape != (3,):
        raise ValueError("position, velocity, and wind must be 3-vectors")
    if not (
        np.isfinite(pos).all() and np.isfinite(vel).all() and np.isfinite(wind).all()
    ):
        raise ValueError("state vectors must be finite")

    pad_pos = np.zeros(3, dtype=np.float64)
    pad_vel = np.zeros(3, dtype=np.float64)
    if isinstance(target_pad, dict):
        pad_pos = np.asarray(
            target_pad.get(
                "position_m",
                target_pad.get("pos_m", target_pad.get("pos", [0.0, 0.0, 0.0])),
            ),
            dtype=np.float64,
        )
        pad_vel = np.asarray(
            target_pad.get(
                "velocity_mps",
                target_pad.get("vel_mps", target_pad.get("vel", [0.0, 0.0, 0.0])),
            ),
            dtype=np.float64,
        )
    elif target_pad is not None:
        p_arr = np.asarray(target_pad, dtype=np.float64).ravel()
        if p_arr.size >= 3:
            pad_pos = p_arr[0:3].copy()
        if p_arr.size >= 6:
            pad_vel = p_arr[3:6].copy()
    if pad_pos.shape != (3,) or pad_vel.shape != (3,):
        raise ValueError("target_pad position and velocity must be 3-vectors")

    return pos, vel, fuel_frac, wind, pad_pos, pad_vel


def _evaluate_candidate_trajectory(
    *,
    r0: np.ndarray,
    v0: np.ndarray,
    pad_pos0: np.ndarray,
    pad_vel: np.ndarray,
    m0: float,
    m_dry: float,
    tf: float,
    params: GFOLDVehicleParams,
    atmo: AtmosphereModel,
    wind: np.ndarray,
    max_tilt_rad: float,
    glide_slope_rad: float,
    touchdown_speed_mps: float,
    n_steps: int,
    available_thrust_n: float,
) -> dict[str, Any]:
    """Evaluate a quadratic-acceleration terminal-upright powered-descent trajectory of duration tf."""
    tf = max(0.25, float(tf))
    ts = np.linspace(0.0, tf, n_steps)
    dt = tf / max(1, n_steps - 1)

    foot_offset = (
        -params.foot_z_m
    )  # positive distance from foot bottom to CoM/body origin
    pad_end = pad_pos0 + pad_vel * tf
    rf = np.array([pad_end[0], pad_end[1], pad_end[2] + foot_offset], dtype=np.float64)
    vf = np.array(
        [pad_vel[0], pad_vel[1], pad_vel[2] - abs(touchdown_speed_mps)],
        dtype=np.float64,
    )
    # Zero net terminal acceleration ensures strictly vertical upright thrust at touchdown.
    af = np.zeros(3, dtype=np.float64)

    dr = rf - r0 - v0 * tf
    dv = vf - v0

    # Exact closed-form Apollo E-Guidance / quadratic net acceleration coefficients:
    # a_net(t) = c0 + c1*(t/tf) + c2*(t/tf)^2
    c0 = (12.0 / (tf * tf)) * dr - (6.0 / tf) * dv + af
    c1 = (-48.0 / (tf * tf)) * dr + (30.0 / tf) * dv - 6.0 * af
    c2 = (36.0 / (tf * tf)) * dr - (24.0 / tf) * dv + 6.0 * af

    g_vec = np.array([0.0, 0.0, -params.gravity_mps2], dtype=np.float64)
    t_max = max(1.0, float(available_thrust_n))
    t_min = params.min_throttle * t_max
    low_g_regime = t_min > 0.92 * m0 * params.gravity_mps2
    tan_gs = math.tan(max(0.0, glide_slope_rad))

    mass = float(m0)
    est_fuel = 0.0
    req_fuel = 0.0
    est_dv = 0.0
    max_g_load = 0.0
    max_q_pa = 0.0
    max_tilt_seen = 0.0
    max_thrust_ratio = 0.0
    min_alt_agl = float("inf")
    gs_violation_m = 0.0
    thrust_violation_n = 0.0
    tilt_violation_rad = 0.0

    points: list[list[float]] = []
    profile: list[dict[str, float]] = []

    for i, t in enumerate(ts):
        s = t / tf
        # Closed-form position, velocity, and net acceleration along the polynomial
        pos = (
            r0
            + v0 * t
            + (
                0.5 * c0 * s * s
                + (1.0 / 6.0) * c1 * (s**3)
                + (1.0 / 12.0) * c2 * (s**4)
            )
            * (tf * tf)
        )
        vel = v0 + (c0 * s + 0.5 * c1 * s * s + (1.0 / 3.0) * c2 * (s**3)) * tf
        a_net = c0 + c1 * s + c2 * s * s

        pad_now = pad_pos0 + pad_vel * t
        alt_agl = float(pos[2] - foot_offset - pad_now[2])
        min_alt_agl = min(min_alt_agl, alt_agl)

        # Glide-slope corridor check (exempt final 0.5 m flare right over pad)
        horiz_err = math.hypot(float(pos[0] - pad_now[0]), float(pos[1] - pad_now[1]))
        if i < n_steps - 1 and alt_agl > 0.5:
            req_alt = tan_gs * max(0.0, horiz_err - 0.5)
            if alt_agl < req_alt:
                gs_violation_m = max(gs_violation_m, req_alt - alt_agl)

        # Atmospheric drag and dynamic pressure
        atmo_sample = atmo.sample(max(0.0, alt_agl))
        v_rel = vel - wind
        v_rel_mag = float(np.linalg.norm(v_rel))
        q_pa = 0.5 * atmo_sample.density_kgm3 * v_rel_mag * v_rel_mag
        max_q_pa = max(max_q_pa, q_pa)

        # Approximate aerodynamic drag deceleration opposing relative velocity
        if v_rel_mag > 1e-4 and q_pa > 1e-6:
            axial_cd = 0.82
            drag_n = q_pa * params.reference_area_m2 * axial_cd
            a_drag = -(drag_n / max(1.0, mass)) * (v_rel / v_rel_mag)
        else:
            a_drag = np.zeros(3, dtype=np.float64)

        a_thrust = a_net - g_vec - a_drag
        a_thrust_mag = float(np.linalg.norm(a_thrust))
        thrust_n = mass * a_thrust_mag

        # Tilt pointing constraint
        if a_thrust_mag > 1e-6:
            cos_tilt = float(np.clip(a_thrust[2] / a_thrust_mag, -1.0, 1.0))
            tilt_rad = math.acos(cos_tilt)
        else:
            tilt_rad = 0.0
        max_tilt_seen = max(max_tilt_seen, tilt_rad)
        if tilt_rad > max_tilt_rad:
            tilt_violation_rad = max(tilt_violation_rad, tilt_rad - max_tilt_rad)

        # Thrust magnitude constraint
        max_thrust_ratio = max(max_thrust_ratio, thrust_n / t_max)
        if thrust_n > t_max:
            thrust_violation_n = max(thrust_violation_n, thrust_n - t_max)
        if not low_g_regime and thrust_n < 0.75 * t_min and i < n_steps - 1:
            thrust_violation_n = max(thrust_violation_n, 0.75 * t_min - thrust_n)

        # Specific impulse interpolation & Tsiolkovsky mass integration
        p_ratio = min(1.0, max(0.0, atmo_sample.pressure_pa / 101_325.0))
        isp = params.isp_vac_s - (params.isp_vac_s - params.isp_sl_s) * p_ratio
        if i < n_steps - 1:
            clamped_t = float(np.clip(thrust_n, 0.0, t_max))
            dm_raw = (clamped_t / max(100.0, isp * STANDARD_GRAVITY_MPS2)) * dt
            req_fuel += dm_raw
            dm = min(dm_raw, max(0.0, mass - m_dry))
            est_fuel += dm
            est_dv += (clamped_t / max(1.0, mass)) * dt
            mass = max(m_dry, mass - dm)

        g_load = a_thrust_mag / STANDARD_GRAVITY_MPS2
        max_g_load = max(max_g_load, g_load)
        speed = float(np.linalg.norm(vel))

        points.append(
            [round(float(pos[0]), 3), round(float(pos[1]), 3), round(float(pos[2]), 3)]
        )
        profile.append(
            {
                "t": round(float(t), 3),
                "alt": round(max(0.0, alt_agl), 3),
                "speed": round(speed, 3),
                "thrust_kn": round(thrust_n / 1000.0, 3),
                "g_load": round(g_load, 3),
                "q_kpa": round(q_pa / 1000.0, 4),
            }
        )

    avail_fuel = max(0.0, m0 - m_dry)
    fuel_shortfall = max(0.0, req_fuel - avail_fuel)
    subterranean_pen = max(0.0, -min_alt_agl - 0.15)

    infeasibility_reasons: list[str] = []
    if thrust_violation_n > 0.03 * t_max:
        infeasibility_reasons.append("thrust_bounds_exceeded")
    if tilt_violation_rad > math.radians(2.5):
        infeasibility_reasons.append("max_tilt_exceeded")
    if gs_violation_m > 1.5:
        infeasibility_reasons.append("glide_slope_violated")
    if subterranean_pen > 0.25:
        infeasibility_reasons.append("ground_clearance_violated")
    if fuel_shortfall > 1e-3:
        infeasibility_reasons.append("insufficient_propellant")

    feasible = len(infeasibility_reasons) == 0

    # Smooth penalized objective for free-final-time optimization (minimizes fuel + violations)
    penalty = (
        1e4 * (thrust_violation_n / t_max) ** 2
        + 5e3 * (tilt_violation_rad / max(0.05, max_tilt_rad)) ** 2
        + 400.0 * (gs_violation_m**2)
        + 5e4 * (subterranean_pen**2)
        + 500.0 * (fuel_shortfall**2)
    )
    cost = est_fuel + penalty

    return {
        "cost": float(cost),
        "feasible": feasible,
        "infeasibility_reasons": infeasibility_reasons,
        "points_m": points,
        "time_to_go_s": round(tf, 3),
        "est_fuel_kg": round(req_fuel, 3),
        "fuel_margin_kg": round(avail_fuel - req_fuel, 3),
        "final_mass_kg": round(mass, 3),
        "est_delta_v_mps": round(est_dv, 3),
        "max_g_load": round(max_g_load, 3),
        "max_q_pa": round(max_q_pa, 2),
        "max_tilt_deg": round(math.degrees(max_tilt_seen), 2),
        "glide_slope_deg": round(math.degrees(glide_slope_rad), 2),
        "planet": atmo.planet.key,
        "profile": profile,
        "c0": c0,
        "a_thrust_0": c0 - g_vec,
    }


def plan_trajectory(
    state: dict[str, Any] | np.ndarray,
    target_pad: dict[str, Any]
    | np.ndarray
    | list[float]
    | tuple[float, ...]
    | None = None,
    vehicle_spec: VehicleSpec | GFOLDVehicleParams | str | dict[str, Any] | None = None,
    planet: str | float | dict[str, Any] | None = "earth",
    *,
    config: GFOLDConfig | None = None,
    gravity_mps2: float | None = None,
    glide_slope_deg: float | None = None,
    max_tilt_deg: float | None = None,
    available_thrust_fraction: float = 1.0,
    n_steps: int | None = None,
) -> dict[str, Any]:
    """Solve a minimum-fuel free-final-time G-FOLD powered-descent trajectory.

    Returns a JSON-serializable mission trajectory dictionary containing:
    `points_m`, `time_to_go_s`, `est_fuel_kg`, `est_delta_v_mps`, `max_g_load`,
    `max_q_pa`, `feasible`, `profile`, plus diagnostic margins.
    """
    cfg = config if config is not None else GFOLDConfig()
    params, atmo = _resolve_vehicle_and_planet(
        vehicle_spec,
        planet,
        fallback_params=GFOLDVehicleParams(),
        gravity_mps2=gravity_mps2,
    )
    r0, v0, fuel_frac, wind, pad_pos0, pad_vel = _parse_state_and_pad(
        state, target_pad, params
    )
    m_dry = params.dry_mass_kg
    m0 = m_dry + fuel_frac * params.max_propellant_kg
    avail_thrust = max(
        0.1 * params.max_thrust_n,
        float(np.clip(available_thrust_fraction, 0.1, 1.0)) * params.max_thrust_n,
    )

    tilt_rad = math.radians(
        cfg.max_tilt_deg if max_tilt_deg is None else float(max_tilt_deg)
    )
    gs_rad = math.radians(
        cfg.glide_slope_deg if glide_slope_deg is None else float(glide_slope_deg)
    )
    steps = int(cfg.planning_steps if n_steps is None else max(8, n_steps))

    # Physics-informed search bounds for free final time tf
    foot_offset = -params.foot_z_m
    alt0 = max(0.5, float(r0[2] - foot_offset - pad_pos0[2]))
    horiz0 = math.hypot(float(r0[0] - pad_pos0[0]), float(r0[1] - pad_pos0[1]))
    speed0 = float(np.linalg.norm(v0 - pad_vel))
    max_net_accel = max(0.5, avail_thrust / max(1.0, m0) - params.gravity_mps2)
    t_brake_min = max(0.8, speed0 / max(0.8, max_net_accel))
    t_lo = max(cfg.t_go_min_s, min(t_brake_min * 0.75, 0.4 * math.sqrt(alt0 + 1.0)))
    t_hi = max(
        t_lo + 4.0,
        min(
            cfg.t_go_max_s,
            max(
                12.0,
                2.5 * math.sqrt(2.0 * alt0 / max(0.5, params.gravity_mps2))
                + 0.35 * horiz0,
            ),
        ),
    )

    # Coarse grid sweep over free final time tf
    grid = np.linspace(t_lo, t_hi, max(10, cfg.t_go_grid_samples))
    best = None
    best_tf = float(grid[0])
    for cand_tf in grid:
        res = _evaluate_candidate_trajectory(
            r0=r0,
            v0=v0,
            pad_pos0=pad_pos0,
            pad_vel=pad_vel,
            m0=m0,
            m_dry=m_dry,
            tf=float(cand_tf),
            params=params,
            atmo=atmo,
            wind=wind,
            max_tilt_rad=tilt_rad,
            glide_slope_rad=gs_rad,
            touchdown_speed_mps=cfg.touchdown_speed_mps,
            n_steps=max(16, steps // 2),
            available_thrust_n=avail_thrust,
        )
        if best is None or res["cost"] < best["cost"]:
            best = res
            best_tf = float(cand_tf)

    # Golden-section local refinement around the best grid point
    dt_grid = float(grid[1] - grid[0]) if len(grid) > 1 else 1.0
    a = max(0.5, best_tf - dt_grid)
    b = best_tf + dt_grid
    phi = 0.5 * (math.sqrt(5.0) - 1.0)
    c = b - phi * (b - a)
    d = a + phi * (b - a)

    def _eval_fast(tf_val: float) -> float:
        return _evaluate_candidate_trajectory(
            r0=r0,
            v0=v0,
            pad_pos0=pad_pos0,
            pad_vel=pad_vel,
            m0=m0,
            m_dry=m_dry,
            tf=tf_val,
            params=params,
            atmo=atmo,
            wind=wind,
            max_tilt_rad=tilt_rad,
            glide_slope_rad=gs_rad,
            touchdown_speed_mps=cfg.touchdown_speed_mps,
            n_steps=max(16, steps // 2),
            available_thrust_n=avail_thrust,
        )["cost"]

    fc = _eval_fast(c)
    fd = _eval_fast(d)
    for _ in range(8):
        if fc < fd:
            b = d
            d = c
            fd = fc
            c = b - phi * (b - a)
            fc = _eval_fast(c)
        else:
            a = c
            c = d
            fc = fd
            d = a + phi * (b - a)
            fd = _eval_fast(d)

    opt_tf = 0.5 * (a + b)
    final = _evaluate_candidate_trajectory(
        r0=r0,
        v0=v0,
        pad_pos0=pad_pos0,
        pad_vel=pad_vel,
        m0=m0,
        m_dry=m_dry,
        tf=opt_tf,
        params=params,
        atmo=atmo,
        wind=wind,
        max_tilt_rad=tilt_rad,
        glide_slope_rad=gs_rad,
        touchdown_speed_mps=cfg.touchdown_speed_mps,
        n_steps=steps,
        available_thrust_n=avail_thrust,
    )
    # Remove internal scratch arrays from public JSON payload
    final.pop("cost", None)
    final.pop("c0", None)
    final.pop("a_thrust_0", None)
    return final


class GFOLDGuidance:
    """Real-time G-FOLD optimal powered-descent trajectory planner and flight controller."""

    def __init__(
        self,
        params: GFOLDVehicleParams | None = None,
        config: GFOLDConfig | None = None,
    ) -> None:
        self.params = params if params is not None else GFOLDVehicleParams()
        self.config = config if config is not None else GFOLDConfig()
        self._last_t_go: float | None = None
        self._touchdown_latched = False
        self._pulse_engine_on = True
        self.last_diagnostics: dict[str, Any] = {}

    @classmethod
    def from_env(cls, env: Any, config: GFOLDConfig | None = None) -> GFOLDGuidance:
        """Build a GFOLDGuidance controller matching a live APOGEE Gymnasium env."""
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
                vehicle,
                planet=planet_key,
                gravity_mps2=gravity,
                dt_s=dt_s,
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
        """Reset online time-to-go warm start and latches between episodes."""
        self._last_t_go = None
        self._touchdown_latched = False
        self._pulse_engine_on = True
        self.last_diagnostics = {}

    def plan_trajectory(
        self,
        state: dict[str, Any] | np.ndarray,
        target_pad: dict[str, Any]
        | np.ndarray
        | list[float]
        | tuple[float, ...]
        | None = None,
        vehicle_spec: VehicleSpec
        | GFOLDVehicleParams
        | str
        | dict[str, Any]
        | None = None,
        planet: str | float | dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Solve a fuel-optimal powered-descent trajectory using this instance's defaults."""
        spec_arg = self.params if vehicle_spec is None else vehicle_spec
        planet_arg = self.params.planet_key if planet is None else planet
        return plan_trajectory(
            state,
            target_pad=target_pad,
            vehicle_spec=spec_arg,
            planet=planet_arg,
            config=self.config,
            **kwargs,
        )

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

    def _solve_optimal_t_go(
        self,
        r_rel: np.ndarray,
        v_rel: np.ndarray,
        gravity: float,
        a_max: float,
        max_tilt_rad: float,
    ) -> float:
        """Fast real-time free-final-time fuel-optimal t_go solver (warm-started)."""
        h = max(0.05, float(r_rel[2]))
        horiz = math.hypot(float(r_rel[0]), float(r_rel[1]))
        vz = float(v_rel[2])
        a_brake = max(0.8, 0.72 * a_max - gravity)

        # Lower bound from kinematic stopping distance and speed
        t_stop_z = max(
            0.4, (-vz + math.sqrt(max(0.0, vz * vz + 2.0 * a_brake * h))) / a_brake
        )
        t_horiz = horiz / max(1.5, min(6.0, 0.35 * a_max * math.tan(max_tilt_rad)))
        t_lo = max(0.6, 0.65 * max(t_stop_z, t_horiz))
        t_hi = max(t_lo + 2.5, min(32.0, 3.0 * t_stop_z + 1.5 * t_horiz + 2.5))

        if self._last_t_go is not None and h > 2.5:
            t_guess = max(t_lo, self._last_t_go - self.params.dt_s)
            lo = max(t_lo, t_guess - 2.5)
            hi = min(t_hi, t_guess + 2.5)
            cands = np.linspace(lo, hi, 11)
        else:
            cands = np.linspace(t_lo, t_hi, 15)

        vf_target = np.array(
            [0.0, 0.0, -self.config.touchdown_speed_mps], dtype=np.float64
        )
        g_vec = np.array([0.0, 0.0, -gravity], dtype=np.float64)
        best_cost = float("inf")
        best_t = float(cands[0])

        for t_go in cands:
            t = float(t_go)
            # Energy-optimal / minimum-fuel ZEM-ZEV polynomial integrated effort proxy
            dr = -r_rel - v_rel * t
            dv = vf_target - v_rel
            c0 = (12.0 / (t * t)) * dr - (6.0 / t) * dv
            c1 = (-48.0 / (t * t)) * dr + (30.0 / t) * dv
            c2 = (36.0 / (t * t)) * dr - (24.0 / t) * dv

            # Evaluate fuel integral and constraint violations at 5 Gauss-like nodes
            fuel_proxy = 0.0
            pen = 0.0
            for s in (0.0, 0.25, 0.5, 0.75, 1.0):
                a_t = (c0 + c1 * s + c2 * s * s) - g_vec
                a_mag = float(np.linalg.norm(a_t))
                fuel_proxy += a_mag * (t / 5.0)
                if a_mag > 0.90 * a_max:
                    pen += 600.0 * ((a_mag / a_max - 0.90) ** 2)
                if a_mag > 1e-6:
                    tilt = math.acos(float(np.clip(a_t[2] / a_mag, -1.0, 1.0)))
                    if tilt > max_tilt_rad:
                        pen += 400.0 * ((tilt - max_tilt_rad) ** 2)
                z_s = (
                    float(r_rel[2])
                    + float(v_rel[2]) * (s * t)
                    + (
                        0.5 * float(c0[2]) * s * s
                        + (1.0 / 6.0) * float(c1[2]) * (s**3)
                        + (1.0 / 12.0) * float(c2[2]) * (s**4)
                    )
                    * (t * t)
                )
                if s < 1.0 and z_s < -0.1:
                    pen += 2000.0 * (z_s * z_s)

            cost = fuel_proxy + pen
            if cost < best_cost:
                best_cost = cost
                best_t = t

        self._last_t_go = best_t
        return best_t

    def compute_action(
        self,
        observation: np.ndarray,
        info: dict[str, Any] | None = None,
    ) -> np.ndarray:
        """Compute bounded float32 TVC+RCS action tracking the minimum-fuel G-FOLD profile."""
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

        # Live vehicle mass, gravity, inertia, CoM, and active engine thrust fraction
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
        lever_arm_m = max(0.5, float(com_body[2]) - p.nozzle_z_m)

        # Engine-out thrust scaling if engine_health list is reported
        engine_health = phys.get("engine_health")
        if isinstance(engine_health, (list, tuple)) and len(engine_health) > 0:
            active_frac = max(
                0.15, sum(1 for h in engine_health if bool(h)) / len(engine_health)
            )
        else:
            active_frac = 1.0
        eff_max_thrust_n = p.max_thrust_n * active_frac

        # Moving pad target (supports fixed pad or offshore drone ship)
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

        rel_pos_xy = pos[:2] - pad_pos[:2]
        rel_vel_xy = vel[:2] - pad_vel[:2]
        rel_alt = max(0.0, alt_agl)
        rel_vz = float(vel[2] - pad_vel[2])
        horiz_dist = float(np.linalg.norm(rel_pos_xy))
        horiz_speed = float(np.linalg.norm(rel_vel_xy))

        # Touchdown cutoff latch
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
            rcs_roll = float(np.clip(-cfg.roll_kd * omega_b[2], -1.0, 1.0))
            self.last_diagnostics = {
                "phase": "touchdown_cutoff",
                "t_go_s": 0.0,
                "mass_kg": mass_kg,
                "tilt_rad": tilt,
                "desired_thrust_n": 0.0,
            }
            return np.array([-1.0, 0.0, 0.0, rcs_roll], dtype=np.float32)

        # Wind / aerodynamic drag feedforward compensation
        if "drag_world_n" in phys and phys["drag_world_n"] is not None:
            drag_accel = np.asarray(phys["drag_world_n"], dtype=np.float64) / mass_kg
        else:
            v_air = vel - wind
            v_air_mag = float(np.linalg.norm(v_air))
            if v_air_mag > 0.25:
                q_pa = q_kpa * 1000.0
                if q_pa <= 1e-6:
                    q_pa = 0.5 * p.air_density_kgm3 * v_air_mag * v_air_mag
                drag_accel = -(q_pa * p.lateral_drag_area_m2 * 0.35 / mass_kg) * (
                    v_air / v_air_mag
                )
            else:
                drag_accel = np.zeros(3, dtype=np.float64)

        wind_ff_xy = -cfg.wind_ff_gain * drag_accel[:2]
        ff_norm = float(np.linalg.norm(wind_ff_xy))
        if ff_norm > cfg.max_wind_ff_accel_mps2:
            wind_ff_xy = wind_ff_xy * (cfg.max_wind_ff_accel_mps2 / ff_norm)

        max_accel = eff_max_thrust_n / mass_kg
        min_engine_accel = p.min_throttle * max_accel
        low_g_regime = min_engine_accel > 0.92 * gravity

        base_max_tilt = math.radians(
            min(cfg.max_tilt_deg, 15.0) if low_g_regime else cfg.max_tilt_deg
        )
        if rel_alt < cfg.tilt_tighten_alt_m and horiz_dist < 2.5 and horiz_speed < 0.65:
            alpha = float(np.clip(rel_alt / max(0.5, cfg.tilt_tighten_alt_m), 0.0, 1.0))
            max_tilt = math.radians(cfg.touchdown_max_tilt_deg) + alpha * (
                base_max_tilt - math.radians(cfg.touchdown_max_tilt_deg)
            )
        elif rel_alt < 1.2:
            max_tilt = min(base_max_tilt, math.radians(4.5))
        else:
            max_tilt = base_max_tilt

        # --- Optimal Powered-Descent Acceleration Command ---
        r_rel = np.array([rel_pos_xy[0], rel_pos_xy[1], rel_alt], dtype=np.float64)
        v_rel = np.array([rel_vel_xy[0], rel_vel_xy[1], rel_vz], dtype=np.float64)
        t_go = self._solve_optimal_t_go(r_rel, v_rel, gravity, max_accel, base_max_tilt)
        g_ratio = min(1.5, max(0.15, gravity / 9.80665))
        grav_scale = min(1.0, max(0.32, math.sqrt(gravity / 9.80665)))

        if rel_alt <= cfg.flare_alt_m and (horiz_dist < 3.0 or low_g_regime):
            # Terminal precision flare: soft vertical landing with well-damped lateral nulling
            phase = "gfold_flare"
            flare_frac = float(np.clip(rel_alt / max(0.5, cfg.flare_alt_m), 0.0, 1.0))
            flare_top = max(
                cfg.touchdown_speed_mps, 0.28 * grav_scale * cfg.flare_alt_m
            )
            target_vz = -(
                cfg.touchdown_speed_mps
                + flare_frac * (flare_top - cfg.touchdown_speed_mps)
            )
            if horiz_speed > 1.15 and rel_alt > 1.0 and not low_g_regime:
                target_vz = max(target_vz, -0.35)
            az_cmd = max(0.12 * gravity, gravity + 2.1 * (target_vz - rel_vz))
            flare_vxy_cap = max(
                0.45, (0.28 * rel_alt + 0.35) * max(0.55, math.sqrt(g_ratio))
            )
            v_xy_cmd = -0.25 * max(0.55, math.sqrt(g_ratio)) * rel_pos_xy
            v_xy_n = float(np.linalg.norm(v_xy_cmd))
            if v_xy_n > flare_vxy_cap:
                v_xy_cmd = v_xy_cmd * (flare_vxy_cap / v_xy_n)
            a_xy_cmd = 0.88 * max(0.25, g_ratio) * (v_xy_cmd - rel_vel_xy) + wind_ff_xy
            target_vz_pulse = target_vz
        elif low_g_regime:
            # Pulsed low-gravity powered descent (Moon/Mars): gravity-scaled glideslope
            # keeps attitude timescale separation and arrests lateral drift + slosh cleanly.
            phase = "gfold_low_g_descent"
            net_brake = max(0.6, 0.80 * max_accel - gravity)
            v_brake = math.sqrt(2.0 * 0.42 * net_brake * max(0.0, rel_alt))
            v_glide = 0.28 * grav_scale * rel_alt + cfg.touchdown_speed_mps
            target_vz = -min(cfg.max_descent_speed_mps, v_brake, v_glide)
            target_vz_pulse = target_vz
            az_cmd = max(0.10 * gravity, gravity + 2.0 * (target_vz - rel_vz))
            lat_speed_cap = min(
                8.0, max(1.0, 0.28 * rel_alt + 0.6) * max(0.55, math.sqrt(g_ratio))
            )
            v_xy_cmd = -0.25 * max(0.55, math.sqrt(g_ratio)) * rel_pos_xy
            v_xy_n = float(np.linalg.norm(v_xy_cmd))
            if v_xy_n > lat_speed_cap:
                v_xy_cmd = v_xy_cmd * (lat_speed_cap / v_xy_n)
            a_xy_cmd = 0.85 * max(0.25, g_ratio) * (v_xy_cmd - rel_vel_xy) + wind_ff_xy
        else:
            # Fuel-optimal ZEM/ZEV + terminal-upright polynomial targeting the vertical flare gate
            phase = "gfold_powered_descent"
            target_vz_pulse = -cfg.touchdown_speed_mps
            z_gate = max(0.0, rel_alt - 0.5 * cfg.flare_alt_m)
            r_gate = np.array([rel_pos_xy[0], rel_pos_xy[1], z_gate], dtype=np.float64)
            vf_des = np.array([0.0, 0.0, -cfg.touchdown_speed_mps], dtype=np.float64)
            blend = float(np.clip(1.0 - rel_alt / 40.0, 0.0, 0.55))
            k_r = (1.0 - blend) * 6.0 + blend * 9.0
            k_v = (1.0 - blend) * 2.0 + blend * 4.5
            t_eff = max(1.6, t_go)
            dr = -r_gate - v_rel * t_eff
            dv = vf_des - v_rel
            a_net_gfold = (k_r / (t_eff * t_eff)) * dr - (k_v / t_eff) * dv

            # Enforce glide-slope safety & braking envelope on vertical acceleration
            net_brake = max(0.6, 0.80 * max_accel - gravity)
            v_brake = math.sqrt(2.0 * 0.42 * net_brake * max(0.0, rel_alt))
            tan_gs = math.tan(math.radians(cfg.glide_slope_deg))
            divert_alt = min(10.0, tan_gs * max(0.0, horiz_dist - 1.2) * 2.6)
            target_vz_cap = -min(cfg.max_descent_speed_mps, v_brake)
            if rel_alt < divert_alt + 2.0 and divert_alt > 1.0:
                az_min_safe = gravity + 1.4 * (0.2 - rel_vz)
            elif rel_vz < target_vz_cap:
                az_min_safe = gravity + 2.2 * (target_vz_cap - rel_vz)
            else:
                az_min_safe = 0.12 * gravity

            az_cmd = max(az_min_safe, float(a_net_gfold[2]) + gravity)

            # Blend G-FOLD lateral acceleration with smooth velocity damping so
            # horizontal speed is cleanly arrested before entering the flare gate.
            v_xy_guide = np.clip(
                -0.25 * max(0.55, math.sqrt(g_ratio)) * rel_pos_xy, -7.5, 7.5
            )
            a_xy_damp = 0.85 * max(0.25, g_ratio) * (v_xy_guide - rel_vel_xy)
            w_gfold = float(np.clip((rel_alt - cfg.flare_alt_m) / 20.0, 0.25, 0.85))
            a_xy_cmd = (
                w_gfold * a_net_gfold[:2] + (1.0 - w_gfold) * a_xy_damp + wind_ff_xy
            )

        # Enforce tilt pointing cone constraint
        az_ref = max(az_cmd, gravity)
        max_lat_accel = az_ref * math.tan(max_tilt)
        a_xy_norm = float(np.linalg.norm(a_xy_cmd))
        if a_xy_norm > max_lat_accel and a_xy_norm > 1e-9:
            a_xy_cmd = a_xy_cmd * (max_lat_accel / a_xy_norm)

        accel_des_world = np.array([a_xy_cmd[0], a_xy_cmd[1], az_ref], dtype=np.float64)
        u_des_world = accel_des_world / max(
            1e-6, float(np.linalg.norm(accel_des_world))
        )

        # --- Thrust Allocation (with Low-Gravity Pulsed Descent) ---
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
                    rel_vz > target_vz_pulse + 0.08
                    and thrust_des < 0.85 * min_engine_thrust
                    and not (rel_alt < 1.5 and rel_vz < -0.65)
                ):
                    self._pulse_engine_on = False
            else:
                if (
                    rel_vz < target_vz_pulse - 0.08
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

        # --- Inner Cascaded Attitude -> Angular-Rate -> TVC Gimbal Loop ---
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

        t_eff_alloc = max(thrust_cmd_n, 0.25 * eff_max_thrust_n)
        alpha_max = (lever_arm_m * t_eff_alloc * math.sin(p.max_gimbal_rad)) / i_xy
        rate_kd = min(cfg.att_rate_kd, max(1.2, 2.2 * math.sqrt(max(0.1, alpha_max))))
        alpha_xy = rate_kd * (omega_des_xy - omega_b[:2])

        # Compensate lateral CoM slosh torque directly in TVC allocation
        tau_x_des = i_xy * float(alpha_xy[0]) + float(com_body[1]) * t_eff_alloc
        tau_y_des = i_xy * float(alpha_xy[1]) - float(com_body[0]) * t_eff_alloc

        denom = lever_arm_m * t_eff_alloc
        pitch_rad = math.asin(float(np.clip(tau_y_des / denom, -0.99, 0.99)))
        yaw_rad = math.asin(float(np.clip(tau_x_des / denom, -0.99, 0.99)))
        pitch_cmd = (pitch_rad - cfg.gimbal_rate_damping * float(gimbal_now[0])) / max(
            1e-4, p.max_gimbal_rad
        )
        yaw_cmd = (yaw_rad - cfg.gimbal_rate_damping * float(gimbal_now[1])) / max(
            1e-4, p.max_gimbal_rad
        )

        rcs_roll = float(np.clip(-cfg.roll_kd * float(omega_b[2]), -1.0, 1.0))
        action = np.clip(
            [throttle_cmd, pitch_cmd, yaw_cmd, rcs_roll], -1.0, 1.0
        ).astype(np.float32)

        self.last_diagnostics = {
            "phase": phase,
            "t_go_s": round(t_go, 3),
            "mass_kg": mass_kg,
            "gravity_mps2": gravity,
            "tilt_rad": tilt,
            "active_engine_frac": active_frac,
            "desired_thrust_n": thrust_cmd_n,
            "desired_accel_world": accel_des_world.tolist(),
        }
        return action

    def __call__(
        self,
        observation: np.ndarray,
        info: dict[str, Any] | None = None,
    ) -> np.ndarray:
        """Callable policy interface matching APOGEE evaluation and server contracts."""
        return self.compute_action(observation, info=info)
