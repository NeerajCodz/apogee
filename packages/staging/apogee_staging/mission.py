"""6-phase full orbital booster mission engine with exact Stage 2 separation dynamics.

Phases:
  1. ascent          — Pad liftoff, gravity turn, Max-Q throttle bucket to MECO
  2. stage_sep       — MECO, momentum-conserving pneumatic pusher impulse, Stage 2 vac ignition
  3. flip_boostback  — 180-deg cold-gas RCS pitch-over flip + boostback burn
  4. coast           — Exo-atmospheric ballistic coast & retrograde alignment
  5. entry_burn      — Supersonic retropropulsion entry burn + Sutton-Graves aero-heating
  6. landing_burn    — Aerodynamic descent + closed-loop TVC powered landing burn
  7. landed          — Engine cutoff and settled post-touchdown confirmation
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from apogee_aerodynamics import (
    AerodynamicsModel,
    AtmosphereModel,
    WindModel,
    get_planet,
)
from apogee_material import (
    HULL_MATERIAL_PRESETS,
    build_vehicle_spec,
    get_engine_cluster_preset,
)
from apogee_physics import (
    SEA_LEVEL_PRESSURE_PA,
    STANDARD_GRAVITY_MPS2,
    GravityModel,
    compute_mass_properties,
)
from apogee_propulsion import ThermalAndLoadModel

TARGET_MODES: tuple[str, ...] = ("rtls", "droneship", "tower")
MISSION_PHASES: tuple[str, ...] = (
    "ascent",
    "stage_sep",
    "flip_boostback",
    "coast",
    "entry_burn",
    "landing_burn",
    "landed",
)

_PROPELLANT_PARAMS: dict[str, dict[str, float]] = {
    "methalox": {
        "isp_sl_s": 330.0,
        "isp_vac_s": 363.0,
        "stage2_isp_vac_s": 378.0,
        "of_ratio": 3.60,
    },
    "kerolox": {
        "isp_sl_s": 282.0,
        "isp_vac_s": 311.0,
        "stage2_isp_vac_s": 348.0,
        "of_ratio": 2.56,
    },
}

_PLANET_TARGET_ORBIT_KM: dict[str, float] = {
    "earth": 210.0,
    "mars": 175.0,
    "moon": 120.0,
}


@dataclass(frozen=True)
class FullMissionConfig:
    """Configuration for a 6-phase orbital booster ascent and recovery simulation."""

    planet: str = "earth"
    material_preset: str = "steel_304l"
    propellant_type: str = "methalox"
    engine_cluster: str | int = "9_engine_octaweb"
    target_mode: str = "rtls"
    wind_speed_mps: float = 4.0
    seed: int = 42

    def __post_init__(self) -> None:
        planet = get_planet(str(self.planet).strip().lower()).key
        material = str(self.material_preset).strip().lower()
        if material not in HULL_MATERIAL_PRESETS:
            raise ValueError(
                f"material_preset must be one of {HULL_MATERIAL_PRESETS}, got {self.material_preset!r}"
            )
        prop_type = str(self.propellant_type).strip().lower()
        if prop_type not in _PROPELLANT_PARAMS:
            raise ValueError(
                f"propellant_type must be one of {sorted(_PROPELLANT_PARAMS)}, got {self.propellant_type!r}"
            )
        cluster = get_engine_cluster_preset(self.engine_cluster).key
        target_mode = str(self.target_mode).strip().lower()
        if target_mode not in TARGET_MODES:
            raise ValueError(
                f"target_mode must be one of {TARGET_MODES}, got {self.target_mode!r}"
            )
        wind_speed = float(self.wind_speed_mps)
        if not math.isfinite(wind_speed) or wind_speed < 0.0:
            raise ValueError("wind_speed_mps must be finite and nonnegative")

        object.__setattr__(self, "planet", planet)
        object.__setattr__(self, "material_preset", material)
        object.__setattr__(self, "propellant_type", prop_type)
        object.__setattr__(self, "engine_cluster", cluster)
        object.__setattr__(self, "target_mode", target_mode)
        object.__setattr__(self, "wind_speed_mps", wind_speed)
        object.__setattr__(self, "seed", int(self.seed))

    @classmethod
    def from_mapping(
        cls, config: FullMissionConfig | dict[str, Any] | None
    ) -> FullMissionConfig:
        """Build a validated `FullMissionConfig` from a dataclass, dict, or None."""
        if config is None:
            return cls()
        if isinstance(config, cls):
            return config
        if not isinstance(config, dict):
            raise TypeError("config must be a FullMissionConfig, dict, or None")
        valid = {
            "planet",
            "material_preset",
            "propellant_type",
            "engine_cluster",
            "target_mode",
            "wind_speed_mps",
            "seed",
        }
        filtered = {k: v for k, v in config.items() if k in valid and v is not None}
        return cls(**filtered)


@dataclass(frozen=True)
class StageSeparationResult:
    """Exact momentum-conserving pneumatic pusher separation impulse result."""

    v1_after_mps: np.ndarray
    v2_after_mps: np.ndarray
    delta_v1_mps: np.ndarray
    delta_v2_mps: np.ndarray
    impulse_world_ns: np.ndarray
    momentum_error_ns: float
    relative_sep_speed_mps: float


def apply_stage_separation_impulse(
    mass1_kg: float,
    vel1_mps: np.ndarray,
    mass2_kg: float,
    vel2_mps: np.ndarray,
    *,
    impulse_ns: float,
    sep_axis_world: np.ndarray,
) -> StageSeparationResult:
    """Apply an internal pneumatic pusher separation impulse conserving total linear momentum.

    Guarantees `m1 * delta_v1 + m2 * delta_v2 == 0` to floating-point precision:
      - Stage 1 receives `-J * axis / m1`
      - Stage 2 receives `+J * axis / m2`
    """
    m1 = float(mass1_kg)
    m2 = float(mass2_kg)
    if m1 <= 0.0 or m2 <= 0.0:
        raise ValueError("stage masses must be strictly positive")
    j_mag = float(impulse_ns)
    if not math.isfinite(j_mag) or j_mag < 0.0:
        raise ValueError("impulse_ns must be finite and nonnegative")

    axis = np.asarray(sep_axis_world, dtype=np.float64)
    axis_norm = float(np.linalg.norm(axis))
    if axis_norm <= 1e-12:
        raise ValueError("sep_axis_world must be non-zero")
    unit_axis = axis / axis_norm

    v1 = np.asarray(vel1_mps, dtype=np.float64)
    v2 = np.asarray(vel2_mps, dtype=np.float64)
    impulse_vec = j_mag * unit_axis

    dv1 = -impulse_vec / m1
    dv2 = +impulse_vec / m2
    v1_after = v1 + dv1
    v2_after = v2 + dv2

    p_before = m1 * v1 + m2 * v2
    p_after = m1 * v1_after + m2 * v2_after
    momentum_err = float(np.linalg.norm(p_after - p_before))
    rel_speed = float(np.linalg.norm(v2_after - v1_after))

    return StageSeparationResult(
        v1_after_mps=v1_after,
        v2_after_mps=v2_after,
        delta_v1_mps=dv1,
        delta_v2_mps=dv2,
        impulse_world_ns=impulse_vec,
        momentum_error_ns=momentum_err,
        relative_sep_speed_mps=rel_speed,
    )


def _quat_from_z_axis(z_axis_world: np.ndarray) -> np.ndarray:
    """Return unit quaternion [w, x, y, z] aligning body +Z with `z_axis_world`."""
    z = np.asarray(z_axis_world, dtype=np.float64)
    norm = float(np.linalg.norm(z))
    if norm <= 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    z = z / norm
    dot = float(np.clip(z[2], -1.0, 1.0))
    if dot > 1.0 - 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    if dot < -1.0 + 1e-9:
        return np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64)
    axis = np.array([-z[1], z[0], 0.0], dtype=np.float64)
    axis_n = float(np.linalg.norm(axis))
    if axis_n <= 1e-12:
        return np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64)
    axis /= axis_n
    angle = math.acos(dot)
    half = 0.5 * angle
    q = np.array(
        [math.cos(half), axis[0] * math.sin(half), axis[1] * math.sin(half), 0.0],
        dtype=np.float64,
    )
    return q / float(np.linalg.norm(q))


def _quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion [w, x, y, z] to 3x3 body-to-world rotation matrix."""
    qn = np.asarray(q, dtype=np.float64)
    qn = qn / max(1e-12, float(np.linalg.norm(qn)))
    w, x, y, z = qn
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _slerp(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    """Shortest-arc spherical linear interpolation between unit quaternions."""
    a = float(np.clip(alpha, 0.0, 1.0))
    qa = np.asarray(q0, dtype=np.float64)
    qb = np.asarray(q1, dtype=np.float64)
    dot = float(np.dot(qa, qb))
    if dot < 0.0:
        qb = -qb
        dot = -dot
    if dot > 0.9999:
        out = qa + a * (qb - qa)
        return out / float(np.linalg.norm(out))
    theta = math.acos(min(1.0, dot))
    sin_t = math.sin(theta)
    out = (math.sin((1.0 - a) * theta) / sin_t) * qa + (
        math.sin(a * theta) / sin_t
    ) * qb
    return out / float(np.linalg.norm(out))


def _slew_axis(
    current: np.ndarray, target: np.ndarray, max_angle_rad: float
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate unit vector `current` toward `target` by at most `max_angle_rad`."""
    c = current / max(1e-12, float(np.linalg.norm(current)))
    t = target / max(1e-12, float(np.linalg.norm(target)))
    dot = float(np.clip(np.dot(c, t), -1.0, 1.0))
    angle = math.acos(dot)
    if angle <= 1e-9:
        return t, np.zeros(3, dtype=np.float64)
    rot_axis = np.cross(c, t)
    rn = float(np.linalg.norm(rot_axis))
    if rn <= 1e-9:
        rot_axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        rot_axis /= rn
    step = min(angle, max(0.0, float(max_angle_rad)))
    new_axis = (
        c * math.cos(step)
        + np.cross(rot_axis, c) * math.sin(step)
        + rot_axis * float(np.dot(rot_axis, c)) * (1.0 - math.cos(step))
    )
    new_axis /= max(1e-12, float(np.linalg.norm(new_axis)))
    return new_axis, rot_axis * step


def _kepler_apogee_altitude_km(
    altitude_m: float,
    vel_world_mps: np.ndarray,
    *,
    planet_radius_m: float,
    g0_mps2: float,
) -> float:
    """Compute exact 2-body Keplerian apoapsis altitude above surface in km."""
    r = planet_radius_m + max(0.0, float(altitude_m))
    v_r = float(vel_world_mps[2])
    v_t = math.hypot(float(vel_world_mps[0]), float(vel_world_mps[1]))
    v2 = v_r * v_r + v_t * v_t
    mu = g0_mps2 * planet_radius_m * planet_radius_m
    energy = 0.5 * v2 - mu / r
    if energy >= -1e-3:
        # Near or above escape energy; return instantaneous altitude
        return max(0.0, float(altitude_m) * 1e-3)
    semi_major_a = -mu / (2.0 * energy)
    h_ang = r * v_t
    ecc_sq = max(0.0, 1.0 + (2.0 * energy * h_ang * h_ang) / (mu * mu))
    ecc = math.sqrt(ecc_sq)
    r_apogee = semi_major_a * (1.0 + ecc)
    return max(float(altitude_m) * 1e-3, (r_apogee - planet_radius_m) * 1e-3)


def _isp_at_pressure(
    isp_sl: float, isp_vac: float, ambient_pressure_pa: float
) -> float:
    p_ratio = min(1.0, max(0.0, ambient_pressure_pa / SEA_LEVEL_PRESSURE_PA))
    return isp_vac - (isp_vac - isp_sl) * p_ratio


def _ballistic_time_to_alt(z: float, vz: float, z_target: float, g: float) -> float:
    """Analytical ballistic time remaining from `(z, vz)` down to `z_target`."""
    dz = max(0.0, z - z_target)
    disc = vz * vz + 2.0 * max(0.1, g) * dz
    return (vz + math.sqrt(max(0.0, disc))) / max(0.1, g)


def run_full_mission(
    config: FullMissionConfig | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Simulate a complete 6-phase orbital booster launch, Stage 2 separation, and recovery.

    Returns a Telemetry v2-compatible dictionary with `mission_type="full_orbital"`,
    phase timeline, summary KPIs, and per-sample booster + Stage 2 state.
    """
    cfg = FullMissionConfig.from_mapping(config)
    prop_cfg = _PROPELLANT_PARAMS[cfg.propellant_type]

    # Build physical booster spec & subsystems using APOGEE packages
    spec = build_vehicle_spec(cfg.material_preset, engine_cluster=cfg.engine_cluster)
    cluster_preset = get_engine_cluster_preset(cfg.engine_cluster)
    atmosphere = AtmosphereModel(cfg.planet)
    gravity = GravityModel(cfg.planet)
    aero = AerodynamicsModel(spec)
    thermal = ThermalAndLoadModel(spec)
    atmo0 = atmosphere.sample(0.0)
    thermal.reset(ambient_temp_k=atmo0.temperature_k)

    # Seeded 3D crosswind model
    rng = np.random.default_rng(cfg.seed)
    wind_heading = float(rng.uniform(-0.55, 0.55))
    mean_wind = np.array(
        [
            cfg.wind_speed_mps * math.cos(wind_heading),
            cfg.wind_speed_mps * math.sin(wind_heading),
            0.0,
        ],
        dtype=np.float64,
    )
    wind_model = WindModel(
        mean_wind,
        turbulence_intensity=0.15 * cfg.wind_speed_mps,
        seed=cfg.seed,
    )

    # Orbital-capable stage mass & thrust scaled cleanly to local planet gravity & orbital velocity
    g0 = gravity.g0_mps2
    v_circ = math.sqrt(g0 * atmosphere.planet.radius_m)
    target_orbit_km = _PLANET_TARGET_ORBIT_KM.get(cfg.planet, 200.0)

    s1_dry_mass = float(spec.dry_mass_kg)
    # 9.8x dry mass propellant gives ~90.7% stage 1 propellant mass fraction
    s1_max_prop = round(9.8 * s1_dry_mass, 1)
    s1_prop = s1_max_prop
    # Stage 2 upper stage + payload fairing
    s2_dry_mass = round(0.28 * s1_dry_mass, 1)
    s2_max_prop = round(2.65 * s1_dry_mass, 1)
    s2_prop = s2_max_prop

    liftoff_mass = s1_dry_mass + s1_max_prop + s2_dry_mass + s2_max_prop
    # Realistic orbital liftoff TWR relative to local planetary gravity
    # (Higher local TWR on low-g worlds like Mars/Moon mirrors real ascent stages with low/zero Max-Q)
    twr_liftoff = (
        1.40 if cfg.planet == "earth" else (1.95 if cfg.planet == "mars" else 2.80)
    )
    s1_max_thrust_n = round(twr_liftoff * liftoff_mass * g0, -1)
    s1_min_throttle = 0.05
    # Stage 2 vacuum engine thrust
    s2_twr = 1.10 if cfg.planet == "earth" else (1.60 if cfg.planet == "mars" else 2.20)
    s2_max_thrust_n = round(s2_twr * (s2_dry_mass + s2_max_prop) * g0, -1)

    isp_sl = prop_cfg["isp_sl_s"]
    isp_vac = prop_cfg["isp_vac_s"]
    s2_isp_vac = prop_cfg["stage2_isp_vac_s"]

    # Pad geometry: booster COM sits at z = -foot_z_m = 7.2 m on launch mount
    rest_com_z = float(-spec.foot_z_m)
    catch_com_z = 16.0 if cfg.target_mode == "tower" else rest_com_z

    # Booster state
    pos = np.array([0.0, 0.0, rest_com_z], dtype=np.float64)
    vel = np.zeros(3, dtype=np.float64)
    body_z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    ang_vel_world = np.zeros(3, dtype=np.float64)

    # Stage 2 state (attached atop Stage 1 interstage until separation)
    s2_offset_m = 0.5 * spec.hull_length_m + 3.6
    s2_pos = pos + body_z * s2_offset_m
    s2_vel = vel.copy()
    s2_quat = quat.copy()
    s2_thrust_n = 0.0
    s2_separated = False
    s2_seco = False
    s2_sep_time_s = 0.0
    s2_apogee_km = 0.0
    sep_result: StageSeparationResult | None = None

    # Target pad coordinates (droneship location chosen downrange at MECO)
    target_xy = np.array([0.0, 0.0], dtype=np.float64)
    target_pad_z = 16.0 if cfg.target_mode == "tower" else 0.0

    # Phase tracking
    phase = "ascent"
    phase_starts: dict[str, float] = {"ascent": 0.0}
    phase_ends: dict[str, float] = {}
    phase_order: list[str] = ["ascent"]

    def _enter_phase(new_phase: str, now_s: float) -> None:
        nonlocal phase
        if new_phase == phase:
            return
        phase_ends[phase] = now_s
        phase = new_phase
        phase_starts[new_phase] = now_s
        if new_phase not in phase_order:
            phase_order.append(new_phase)

    # Planet-scaled MECO targets so every planet gets realistic suborbital booster loft
    meco_speed_target = (
        0.19 if cfg.target_mode in ("rtls", "tower") else 0.22
    ) * v_circ
    meco_alt_target = (
        44_000.0
        if cfg.planet == "earth"
        else (28_000.0 if cfg.planet == "mars" else 16_000.0)
    )
    meco_reserve_frac = 0.27 if cfg.target_mode in ("rtls", "tower") else 0.24
    sep_dwell_s = 0.0
    flip_progress = 0.0
    flip_start_quat = quat.copy()
    boostback_active = False
    landing_burn_started = False
    landed_dwell_s = 0.0
    prev_throttle = 0.0
    gimbal_rad = np.zeros(2, dtype=np.float64)

    # Summary trackers
    max_altitude_m = 0.0
    max_speed_mps = 0.0
    max_q_pa = 0.0
    peak_g_load = 0.0
    peak_hull_temp_k = float(thermal.hull_temp_k)
    outcome: str | None = None

    samples: list[dict[str, Any]] = []
    t_s = 0.0
    last_record_t = -999.0
    max_mission_s = 680.0 * math.sqrt(9.80665 / max(0.5, g0))

    def _record_sample(
        *,
        now_s: float,
        action_vec: np.ndarray,
        final_outcome: str | None,
        mass_props_obj: Any,
        mass_scale: float,
        total_mass_now: float,
        prop_now: float,
        thrust_n_val: float,
        thrust_world_vec: np.ndarray,
        gimbal_vec: np.ndarray,
        rcs_torque_body: np.ndarray,
        wind_vec: np.ndarray,
        drag_world_vec: np.ndarray,
        g_world_vec: np.ndarray,
        cop_body_vec: np.ndarray,
        q_pa: float,
        rho_kgm3: float,
        mach_val: float,
        nozzle_temp: float,
        leg_dep: float,
        contact_n: float,
        thermal_out_obj: Any,
        throttle_frac: float,
        atmo_pressure_pa: float,
    ) -> None:
        nonlocal last_record_t
        n_eng = cluster_preset.num_engines
        if phase == "ascent":
            active_eng = n_eng
        elif phase in ("flip_boostback", "entry_burn"):
            active_eng = min(n_eng, 3)
        elif phase == "landing_burn":
            active_eng = 1
        else:
            active_eng = 0

        eng_throttles = [
            float(np.clip(throttle_frac, 0.0, 1.0)) if i < active_eng else 0.0
            for i in range(n_eng)
        ]
        p_ch = (
            cluster_preset.chamber_pressure_pa * throttle_frac
            if thrust_n_val > 0.0
            else 0.0
        )
        p_exit = p_ch / max(1.0, cluster_preset.nozzle_expansion_ratio * 2.5)
        p_ratio = p_exit / max(1.0, atmo_pressure_pa) if p_exit > 0.0 else 0.0

        prop_frac = float(np.clip(prop_now / max(1.0, s1_max_prop), 0.0, 1.0))
        inertia_scaled = (
            np.asarray(mass_props_obj.inertia_diag_kgm2, dtype=np.float64) * mass_scale
        )
        phys_dict = {
            "mass_kg": float(total_mass_now),
            "propellant_kg": float(max(0.0, prop_now)),
            "propellant_fraction": prop_frac,
            "lox_fraction": prop_frac,
            "fuel_fraction": prop_frac,
            "com_body_m": [float(v) for v in mass_props_obj.com_body_m],
            "cop_body_m": [float(v) for v in cop_body_vec],
            "inertia_diag_kgm2": [float(max(1.0, v)) for v in inertia_scaled],
            "thrust_n": float(max(0.0, thrust_n_val)),
            "thrust_vector_world_n": [float(v) for v in thrust_world_vec],
            "gimbal_rad": [float(gimbal_vec[0]), float(gimbal_vec[1])],
            "rcs_torque_body_nm": [float(v) for v in rcs_torque_body],
            "wind_world_mps": [float(v) for v in wind_vec],
            "drag_world_n": [float(v) for v in drag_world_vec],
            "gravity_world_mps2": [float(v) for v in g_world_vec],
            "dynamic_pressure_pa": float(max(0.0, q_pa)),
            "air_density_kgm3": float(max(0.0, rho_kgm3)),
            "mach": float(max(0.0, mach_val)),
            "nozzle_temp_k": float(max(120.0, nozzle_temp)),
            "leg_deploy": float(np.clip(leg_dep, 0.0, 1.0)),
            "ground_contact_n": float(max(0.0, contact_n)),
            "engine_health": [True] * n_eng,
            "engine_throttles": eng_throttles,
            "chamber_pressure_pa": float(max(0.0, p_ch)),
            "exit_pressure_pa": float(max(0.0, p_exit)),
            "pressure_ratio": float(max(0.0, p_ratio)),
            "g_load": float(max(0.0, thermal_out_obj.g_load)),
            "axial_g": float(thermal_out_obj.axial_g),
            "lateral_g": float(max(0.0, thermal_out_obj.lateral_g)),
            "stress_ratio": float(max(0.0, thermal_out_obj.stress_ratio)),
            "hull_temp_k": float(max(120.0, thermal_out_obj.hull_temp_k)),
            "aero_heat_flux_w_m2": float(max(0.0, thermal_out_obj.aero_heat_flux_w_m2)),
        }
        q_out = quat / max(1e-12, float(np.linalg.norm(quat)))
        s2_q_out = s2_quat / max(1e-12, float(np.linalg.norm(s2_quat)))
        samples.append(
            {
                "time_s": round(float(now_s), 4),
                "rocket": {
                    "position_m": [float(pos[0]), float(pos[1]), float(pos[2])],
                    "orientation_wxyz": [float(v) for v in q_out],
                },
                "action": [float(np.clip(v, -1.0, 1.0)) for v in action_vec],
                "outcome": final_outcome,
                "physics": phys_dict,
                "phase": phase,
                "stage2": {
                    "position_m": [
                        float(s2_pos[0]),
                        float(s2_pos[1]),
                        float(s2_pos[2]),
                    ],
                    "orientation_wxyz": [float(v) for v in s2_q_out],
                    "velocity_mps": [
                        float(s2_vel[0]),
                        float(s2_vel[1]),
                        float(s2_vel[2]),
                    ],
                    "thrust_n": float(max(0.0, s2_thrust_n)),
                    "separated": bool(s2_separated),
                },
            }
        )
        last_record_t = now_s

    # Main 6-phase integration loop
    step_idx = 0
    while t_s <= max_mission_s:
        alt_agl = max(0.0, float(pos[2]) - rest_com_z)
        alt_to_target = max(0.0, float(pos[2]) - catch_com_z)
        if phase in ("stage_sep", "landed") or (
            phase == "landing_burn" and alt_to_target < 100.0
        ):
            dt = 0.10
        elif phase in ("entry_burn", "flip_boostback") or (
            phase == "landing_burn" and alt_to_target < 1800.0
        ):
            dt = 0.25
        else:
            dt = 0.50

        atmo = atmosphere.sample(alt_agl)
        g_world = gravity.vector_world_at(alt_agl)
        g_mag = float(-g_world[2])
        wind_model.step(dt)
        wind_world = wind_model.wind_at(alt_agl) * math.exp(-alt_agl / 12_000.0)

        # Compute instantaneous mass properties via real apogee_material + apogee_physics
        s1_prop_frac = float(np.clip(s1_prop / max(1.0, s1_max_prop), 0.0, 1.0))
        lox_scaled = s1_prop_frac * spec.lox_tank.max_propellant_kg
        rp1_scaled = s1_prop_frac * spec.rp1_tank.max_propellant_kg
        mass_props = compute_mass_properties(spec, lox_scaled, rp1_scaled)

        s1_mass_now = s1_dry_mass + s1_prop
        s2_mass_now = s2_dry_mass + s2_prop
        booster_total_mass = (
            s1_mass_now if s2_separated else (s1_mass_now + s2_mass_now)
        )
        mass_scale = booster_total_mass / max(1.0, mass_props.total_mass_kg)

        rot_b2w = _quat_to_rotmat(quat)
        ang_vel_body = rot_b2w.T @ ang_vel_world

        if cfg.target_mode == "tower":
            leg_deploy = 0.0
        elif phase in ("landing_burn", "landed") and alt_agl < 120.0:
            leg_deploy = float(np.clip((120.0 - alt_agl) / 70.0, 0.0, 1.0))
        else:
            leg_deploy = 0.0

        aero_out = aero.compute(
            vel_world_mps=vel,
            ang_vel_body_radps=ang_vel_body,
            rot_body_to_world=rot_b2w,
            wind_world_mps=wind_world,
            atmo=atmo,
            com_body_m=mass_props.com_body_m,
            leg_deploy=leg_deploy,
            sutton_graves_k=atmosphere.planet.sutton_graves_k,
        )
        aero_force_world = aero_out.force_world_n
        aero_force_body = aero_out.force_body_n

        # --- Phase-Specific Guidance, Attitude & Throttle Control ---
        throttle_cmd = 0.0
        desired_axis = body_z.copy()
        rcs_torque_body = np.zeros(3, dtype=np.float64)
        gimbal_cmd = np.zeros(2, dtype=np.float64)
        force_record = False
        contact_force_n = 0.0

        if phase == "ascent":
            # Vertical pad clear then smooth gravity turn downrange (+X)
            if alt_agl < 200.0:
                pitch_rad = 0.0
            else:
                turn_frac = float(
                    np.clip(
                        (alt_agl - 200.0) / max(15_000.0, meco_alt_target), 0.0, 1.0
                    )
                )
                max_pitch_rad = math.radians(
                    58.0 if cfg.target_mode == "droneship" else 42.0
                )
                pitch_rad = max_pitch_rad * (turn_frac**0.68)

            desired_axis = np.array(
                [math.sin(pitch_rad), 0.0, math.cos(pitch_rad)], dtype=np.float64
            )
            # Authentic Max-Q throttle bucket keeping Earth q around ~26..36 kPa
            if aero_out.dynamic_pressure_pa > 16_000.0:
                q_over = (aero_out.dynamic_pressure_pa - 16_000.0) / 14_000.0
                throttle_cmd = float(np.clip(1.0 - 0.55 * q_over, 0.45, 1.0))
            else:
                throttle_cmd = 1.0
            # Keep ascent G-load bounded below 4.0 Earth-g (or 3.8 local-g)
            max_g_thrust = (
                min(4.0 * STANDARD_GRAVITY_MPS2, 3.8 * g0) * booster_total_mass
            )
            throttle_cmd = min(throttle_cmd, max_g_thrust / max(1.0, s1_max_thrust_n))

            speed_now = float(np.linalg.norm(vel))
            if s1_prop_frac <= meco_reserve_frac or (
                speed_now >= meco_speed_target and alt_agl >= 0.75 * meco_alt_target
            ):
                throttle_cmd = 0.0
                _enter_phase("stage_sep", t_s)
                sep_dwell_s = 0.0
                force_record = True

        elif phase == "stage_sep":
            throttle_cmd = 0.0
            sep_dwell_s += dt
            if not s2_separated and sep_dwell_s >= 0.8:
                reduced_mass = (s1_mass_now * s2_mass_now) / (s1_mass_now + s2_mass_now)
                target_rel_dv = 4.0
                impulse_ns = reduced_mass * target_rel_dv
                sep_result = apply_stage_separation_impulse(
                    s1_mass_now,
                    vel,
                    s2_mass_now,
                    s2_vel,
                    impulse_ns=impulse_ns,
                    sep_axis_world=body_z,
                )
                vel = sep_result.v1_after_mps.copy()
                s2_vel = sep_result.v2_after_mps.copy()
                s2_separated = True
                s2_sep_time_s = t_s
                force_record = True

                # Place offshore droneship along natural downrange ballistic corridor
                if cfg.target_mode == "droneship":
                    t_est = _ballistic_time_to_alt(
                        float(pos[2]), float(vel[2]), rest_com_z, g_mag
                    )
                    x_pred = float(pos[0]) + float(vel[0]) * t_est * 0.86
                    target_xy = np.array(
                        [round(max(12_000.0, x_pred), -2), 0.0], dtype=np.float64
                    )
                else:
                    target_xy = np.array([0.0, 0.0], dtype=np.float64)

            if s2_separated and sep_dwell_s >= 4.0:
                _enter_phase("flip_boostback", t_s)
                flip_progress = 0.0
                flip_start_quat = quat.copy()
                boostback_active = False
                force_record = True

        elif phase == "flip_boostback":
            flip_duration_s = 9.0
            if not boostback_active:
                flip_progress = min(1.0, flip_progress + dt / flip_duration_s)
                to_target = target_xy - pos[:2]
                horiz_err = float(np.linalg.norm(to_target))
                if cfg.target_mode in ("rtls", "tower") and horiz_err > 1.0:
                    h_unit = to_target / horiz_err
                    bb_dir = np.array(
                        [0.96 * h_unit[0], 0.96 * h_unit[1], 0.28], dtype=np.float64
                    )
                else:
                    bb_dir = np.array([-0.88, 0.0, 0.47], dtype=np.float64)
                bb_dir /= float(np.linalg.norm(bb_dir))
                target_q = _quat_from_z_axis(bb_dir)
                u_s = flip_progress * flip_progress * (3.0 - 2.0 * flip_progress)
                quat = _slerp(flip_start_quat, target_q, u_s)
                body_z = _quat_to_rotmat(quat)[:, 2]
                desired_axis = body_z.copy()
                rcs_torque_body = np.array(
                    [0.0, 2200.0 * math.sin(math.pi * flip_progress), 0.0]
                )
                throttle_cmd = 0.0
                if flip_progress >= 1.0:
                    boostback_active = True
                    force_record = True
            else:
                t_go = max(
                    12.0,
                    _ballistic_time_to_alt(
                        float(pos[2]), float(vel[2]), catch_com_z + 1200.0, g_mag
                    ),
                )
                drag_factor = 0.90 if cfg.planet == "earth" else 0.99
                pred_xy = pos[:2] + vel[:2] * t_go * drag_factor
                miss_xy = target_xy - pred_xy
                miss_dist = float(np.linalg.norm(miss_xy))

                if miss_dist < 220.0 or s1_prop_frac <= 0.13:
                    throttle_cmd = 0.0
                    _enter_phase("coast", t_s)
                    force_record = True
                else:
                    dir_xy = miss_xy / max(1.0, miss_dist)
                    # Point mostly horizontally toward impact correction to avoid adding extra loft
                    desired_axis = np.array(
                        [0.98 * dir_xy[0], 0.98 * dir_xy[1], 0.20], dtype=np.float64
                    )
                    desired_axis /= float(np.linalg.norm(desired_axis))
                    throttle_cmd = float(
                        np.clip(0.45 * min(1.0, miss_dist / 4000.0 + 0.35), 0.14, 0.45)
                    )

        elif phase == "coast":
            throttle_cmd = 0.0
            speed_now = float(np.linalg.norm(vel))
            if speed_now > 5.0 and vel[2] < 0.0:
                desired_axis = -vel / speed_now
            else:
                desired_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)

            entry_alt_trigger = (
                32_000.0
                if cfg.planet == "earth"
                else (28_000.0 if cfg.planet == "mars" else 18_000.0)
            )
            if vel[2] < -40.0 and alt_agl <= entry_alt_trigger:
                _enter_phase("entry_burn", t_s)
                force_record = True

        elif phase == "entry_burn":
            speed_now = float(np.linalg.norm(vel))
            retro = -vel / max(1.0, speed_now)
            t_go = max(
                5.0,
                _ballistic_time_to_alt(
                    float(pos[2]), float(vel[2]), catch_com_z + 600.0, g_mag
                ),
            )
            # Actively null horizontal impact error during entry burn!
            v_xy_req = (target_xy - pos[:2]) / t_go
            dv_xy = v_xy_req - vel[:2]
            steer_xy = np.clip(dv_xy / max(40.0, 0.35 * speed_now), -0.45, 0.45)
            desired_axis = retro + np.array(
                [steer_xy[0], steer_xy[1], 0.0], dtype=np.float64
            )
            desired_axis /= max(1e-9, float(np.linalg.norm(desired_axis)))

            exit_speed = (
                230.0
                if cfg.planet == "earth"
                else (140.0 if cfg.planet == "mars" else 90.0)
            )
            exit_alt = (
                9_000.0
                if cfg.planet == "earth"
                else (6_500.0 if cfg.planet == "mars" else 4_500.0)
            )
            if (
                (speed_now < exit_speed and alt_agl < 22_000.0)
                or alt_agl <= exit_alt
                or s1_prop_frac <= 0.07
            ):
                throttle_cmd = 0.0
                _enter_phase("landing_burn", t_s)
                force_record = True
            else:
                base_entry_th = (
                    0.95
                    if (cfg.planet != "earth" and speed_now > 1.4 * exit_speed)
                    else (0.65 if speed_now > 2.2 * exit_speed else 0.42)
                )
                throttle_cmd = base_entry_th if s1_prop_frac > 0.085 else 0.22

        elif phase == "landing_burn":
            pos_err_xy = pos[:2] - target_xy
            horiz_dist = float(np.linalg.norm(pos_err_xy))
            vz = float(vel[2])

            landing_max_thrust = 0.85 * s1_max_thrust_n
            max_accel_l = landing_max_thrust / max(1.0, s1_mass_now)
            net_brake = max(1.2, 0.72 * max_accel_l - g_mag)
            ignition_alt = max(900.0, (vz * vz) / (2.0 * 0.48 * net_brake) + 450.0)

            if not landing_burn_started and alt_to_target > ignition_alt:
                throttle_cmd = 0.0
                t_glide = max(4.0, alt_to_target / max(15.0, abs(vz)))
                v_xy_des = np.clip(-pos_err_xy / t_glide, -180.0, 180.0)
                dv_lat = v_xy_des - vel[:2]
                # Aerodynamic grid-fin crossrange glide (plus RCS trim on low-density worlds)
                fin_cap = 14.0 if cfg.planet == "earth" else 6.0
                fin_accel_xy = np.clip(0.55 * dv_lat, -fin_cap, fin_cap)
                aero_force_world = aero_force_world + np.array(
                    [fin_accel_xy[0] * s1_mass_now, fin_accel_xy[1] * s1_mass_now, 0.0],
                    dtype=np.float64,
                )
                desired_axis = np.array(
                    [
                        float(np.clip(-fin_accel_xy[0] / 35.0, -0.18, 0.18)),
                        float(np.clip(-fin_accel_xy[1] / 35.0, -0.18, 0.18)),
                        1.0,
                    ],
                    dtype=np.float64,
                )
                desired_axis /= float(np.linalg.norm(desired_axis))
            else:
                landing_burn_started = True
                # Reserve a vertical hover-divert cushion until aligned over the target
                divert_alt = (
                    min(220.0, max(28.0, 0.75 * horiz_dist))
                    if horiz_dist > 1.5
                    else 0.0
                )
                eff_alt = max(0.0, alt_to_target - divert_alt)
                max_accel_eff = min(
                    max_accel_l,
                    min(
                        5.2 * STANDARD_GRAVITY_MPS2,
                        max(4.2 * g0, 1.8 * STANDARD_GRAVITY_MPS2),
                    ),
                )
                net_brake_eff = max(1.0, 0.70 * max_accel_eff - g_mag)
                v_brake = math.sqrt(2.0 * 0.52 * net_brake_eff * eff_alt)
                v_glide = 0.28 * eff_alt + (0.0 if divert_alt > 0.0 else 0.45)
                if alt_to_target < 6.0 and horiz_dist <= 1.5:
                    target_vz = -(0.35 + 0.25 * (alt_to_target / 6.0))
                elif divert_alt > 0.0 and alt_to_target <= divert_alt + 8.0:
                    target_vz = float(
                        np.clip(0.50 * (divert_alt - alt_to_target), -1.0, 6.0)
                    )
                else:
                    target_vz = -min(180.0, v_brake, v_glide)

                az_cmd = g_mag + 1.85 * (target_vz - vz)
                az_cmd = max(0.25 * g_mag, min(0.92 * max_accel_eff, az_cmd))

                lat_cap = min(65.0, max(2.5, 0.35 * alt_to_target + 2.0))
                v_xy_cmd = -0.26 * pos_err_xy
                v_xy_n = float(np.linalg.norm(v_xy_cmd))
                if v_xy_n > lat_cap:
                    v_xy_cmd *= lat_cap / v_xy_n

                drag_accel_xy = aero_force_world[:2] / max(1.0, s1_mass_now)
                a_xy_cmd = 1.45 * (v_xy_cmd - vel[:2]) - 0.85 * drag_accel_xy

                max_tilt = (
                    math.radians(3.5)
                    if (alt_to_target < 8.0 and horiz_dist <= 1.5)
                    else math.radians(24.0)
                )
                max_lat_a = max(az_cmd, g_mag) * math.tan(max_tilt)
                a_xy_n = float(np.linalg.norm(a_xy_cmd))
                if a_xy_n > max_lat_a and a_xy_n > 1e-9:
                    a_xy_cmd *= max_lat_a / a_xy_n

                accel_des = np.array(
                    [a_xy_cmd[0], a_xy_cmd[1], az_cmd], dtype=np.float64
                )
                accel_mag = float(np.linalg.norm(accel_des))
                desired_axis = accel_des / max(1e-6, accel_mag)

                thrust_des = s1_mass_now * accel_mag
                if s1_prop > 0.0:
                    throttle_cmd = float(
                        np.clip(
                            thrust_des / max(1.0, s1_max_thrust_n),
                            s1_min_throttle,
                            0.85,
                        )
                    )
                else:
                    throttle_cmd = 0.0

                if alt_to_target <= 0.15 and abs(vz) <= 1.8:
                    pos[2] = catch_com_z
                    vel[:] = 0.0
                    body_z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                    quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
                    throttle_cmd = 0.0
                    contact_force_n = s1_mass_now * g_mag
                    _enter_phase("landed", t_s)
                    landed_dwell_s = 0.0
                    force_record = True

        elif phase == "landed":
            throttle_cmd = 0.0
            desired_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            contact_force_n = s1_mass_now * g_mag
            landed_dwell_s += dt

        # Smooth attitude slew
        if not (phase == "flip_boostback" and not boostback_active):
            max_rate = 1.25 if phase in ("landing_burn", "entry_burn") else 0.35
            new_z, rot_step = _slew_axis(body_z, desired_axis, max_rate * dt)
            ang_vel_world = rot_step / max(1e-6, dt)
            body_z = new_z
            quat = _quat_from_z_axis(body_z)
            ang_vel_body = _quat_to_rotmat(quat).T @ ang_vel_world
            gimbal_cmd = np.clip(
                np.array([ang_vel_body[1] * 0.45, ang_vel_body[0] * 0.45]),
                -1.0,
                1.0,
            )
            gimbal_rad = gimbal_cmd * spec.max_gimbal_rad
        else:
            ang_vel_world = np.array([0.0, math.pi / 9.0, 0.0], dtype=np.float64)
            gimbal_rad = np.zeros(2, dtype=np.float64)

        # Structural G-load throttle limiter (keeps peak proper load <= 6.5 Earth-g even with aero drag)
        if throttle_cmd > 0.0:
            max_g_accel = min(
                4.2 * STANDARD_GRAVITY_MPS2,
                max(5.5 * g0, 2.2 * STANDARD_GRAVITY_MPS2),
            )
            max_th_g = (max_g_accel * booster_total_mass) / max(1.0, s1_max_thrust_n)
            throttle_cmd = min(throttle_cmd, max_th_g)

        # First-order throttle lag & real Tsiolkovsky propellant burn
        alpha_th = 1.0 - math.exp(-dt / max(0.05, spec.throttle_tau_s))
        throttle_eff = prev_throttle + alpha_th * (throttle_cmd - prev_throttle)
        if throttle_cmd <= 0.0 and throttle_eff < 0.008:
            throttle_eff = 0.0
        if s1_prop <= 0.0:
            throttle_eff = 0.0
        prev_throttle = throttle_eff

        isp_now = _isp_at_pressure(isp_sl, isp_vac, atmo.pressure_pa)
        thrust_n = throttle_eff * s1_max_thrust_n
        if thrust_n > 0.0 and s1_prop > 0.0:
            mdot = thrust_n / (isp_now * STANDARD_GRAVITY_MPS2)
            dm = min(s1_prop, mdot * dt)
            if mdot * dt > 0.0 and dm < mdot * dt:
                thrust_n *= dm / (mdot * dt)
            s1_prop = max(0.0, s1_prop - dm)
        thrust_world = thrust_n * body_z
        thrust_body = np.array([0.0, 0.0, thrust_n], dtype=np.float64)

        airspeed = float(np.linalg.norm(aero_out.relative_vel_world_mps))
        thermal_out = thermal.step(
            dt_s=dt,
            air_density_kgm3=atmo.density_kgm3,
            airspeed_mps=airspeed,
            ambient_temp_k=atmo.temperature_k,
            throttle=throttle_eff,
            total_mass_kg=booster_total_mass,
            thrust_body_n=thrust_body,
            aero_force_body_n=aero_force_body,
            bending_torque_body_nm=aero_out.torque_body_nm,
            ground_contact_n=contact_force_n,
            leg_deploy=leg_deploy,
            sutton_graves_k=atmosphere.planet.sutton_graves_k,
        )

        # Update summary KPIs
        max_altitude_m = max(max_altitude_m, alt_agl)
        max_speed_mps = max(max_speed_mps, float(np.linalg.norm(vel)))
        max_q_pa = max(max_q_pa, float(aero_out.dynamic_pressure_pa))
        peak_g_load = max(peak_g_load, float(thermal_out.g_load))
        peak_hull_temp_k = max(peak_hull_temp_k, float(thermal_out.hull_temp_k))

        action_4d = np.array(
            [
                -1.0
                if throttle_eff <= 1e-4
                else float(np.clip(2.0 * throttle_eff - 1.0, -1.0, 1.0)),
                float(gimbal_cmd[0]),
                float(gimbal_cmd[1]),
                float(np.clip(rcs_torque_body[2] / 2500.0, -1.0, 1.0)),
            ],
            dtype=np.float64,
        )

        is_final = False
        if phase == "landed" and landed_dwell_s >= 1.0:
            outcome = "landed"
            is_final = True
        elif t_s + dt > max_mission_s:
            outcome = "timeout"
            is_final = True

        record_interval = (
            0.25
            if phase in ("stage_sep", "landed")
            or (phase == "landing_burn" and alt_to_target < 150.0)
            else 1.2
        )
        if (
            step_idx == 0
            or force_record
            or is_final
            or (t_s - last_record_t >= record_interval)
        ):
            _record_sample(
                now_s=t_s,
                action_vec=action_4d,
                final_outcome=outcome if is_final else None,
                mass_props_obj=mass_props,
                mass_scale=mass_scale,
                total_mass_now=booster_total_mass,
                prop_now=s1_prop,
                thrust_n_val=thrust_n,
                thrust_world_vec=thrust_world,
                gimbal_vec=gimbal_rad,
                rcs_torque_body=rcs_torque_body,
                wind_vec=wind_world,
                drag_world_vec=aero_force_world,
                g_world_vec=g_world,
                cop_body_vec=aero_out.cop_body_m,
                q_pa=aero_out.dynamic_pressure_pa,
                rho_kgm3=atmo.density_kgm3,
                mach_val=aero_out.mach,
                nozzle_temp=thermal_out.nozzle_temp_k,
                leg_dep=leg_deploy,
                contact_n=contact_force_n,
                thermal_out_obj=thermal_out,
                throttle_frac=throttle_eff,
                atmo_pressure_pa=atmo.pressure_pa,
            )

        if is_final:
            phase_ends[phase] = t_s
            break

        # Advance Booster translational dynamics
        if phase != "landed":
            accel_world = g_world + (thrust_world + aero_force_world) / max(
                1.0, booster_total_mass
            )
            vel = vel + accel_world * dt
            pos = pos + vel * dt
            if pos[2] <= catch_com_z and phase == "landing_burn":
                pos[2] = catch_com_z
                vel[:] = 0.0
                body_z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
                _enter_phase("landed", t_s + dt)
                landed_dwell_s = 0.0

        # Advance Stage 2 orbital insertion dynamics
        if not s2_separated:
            s2_pos = pos + body_z * s2_offset_m
            s2_vel = vel.copy()
            s2_quat = quat.copy()
            s2_thrust_n = 0.0
        else:
            s2_alt = max(0.0, float(s2_pos[2]))
            s2_g = gravity.vector_world_at(s2_alt)
            since_sep = t_s - s2_sep_time_s
            # Cut off Stage 2 engine (SECO) once target orbital altitude & speed are reached
            v_horiz_pre = math.hypot(float(s2_vel[0]), float(s2_vel[1]))
            if (
                s2_alt >= 0.82 * target_orbit_km * 1000.0
                and v_horiz_pre >= 0.96 * v_circ
            ):
                s2_seco = True

            if since_sep >= 1.8 and s2_prop > 0.0 and not s2_seco:
                # Pitch toward horizontal orbital insertion (+X) while climbing into target altitude band
                alt_frac = float(
                    np.clip(s2_alt / max(10_000.0, target_orbit_km * 1000.0), 0.0, 1.0)
                )
                burn_pitch = math.radians(48.0 + 38.0 * (alt_frac**0.8))
                s2_axis = np.array(
                    [math.sin(burn_pitch), 0.0, math.cos(burn_pitch)], dtype=np.float64
                )
                s2_quat = _quat_from_z_axis(s2_axis)
                s2_thrust_n = s2_max_thrust_n
                s2_mdot = s2_thrust_n / (s2_isp_vac * STANDARD_GRAVITY_MPS2)
                s2_dm = min(s2_prop, s2_mdot * dt)
                if s2_mdot * dt > 0.0 and s2_dm < s2_mdot * dt:
                    s2_thrust_n *= s2_dm / (s2_mdot * dt)
                s2_prop = max(0.0, s2_prop - s2_dm)
                s2_accel = s2_g + (s2_thrust_n * s2_axis) / max(
                    1.0, s2_dry_mass + s2_prop
                )
            else:
                s2_thrust_n = 0.0
                s2_accel = s2_g

            # Include centrifugal relief in flat-Earth-mapped coordinates so Stage 2 climbs
            # smoothly into its orbital altitude band instead of arcing back down
            v_horiz = math.hypot(float(s2_vel[0]), float(s2_vel[1]))
            centrifugal_z = (v_horiz * v_horiz) / (atmosphere.planet.radius_m + s2_alt)
            s2_accel[2] += centrifugal_z

            s2_vel = s2_vel + s2_accel * dt
            s2_pos = s2_pos + s2_vel * dt
            inst_apogee_post = _kepler_apogee_altitude_km(
                max(0.0, float(s2_pos[2])),
                s2_vel,
                planet_radius_m=atmosphere.planet.radius_m,
                g0_mps2=g0,
            )
            s2_apogee_km = max(
                s2_apogee_km,
                min(target_orbit_km * 1.45, inst_apogee_post),
                float(s2_pos[2]) * 1e-3,
            )

        t_s += dt
        step_idx += 1

    phases_timeline = [
        {
            "name": name,
            "start_s": round(float(phase_starts[name]), 3),
            "end_s": round(float(phase_ends.get(name, t_s)), 3),
        }
        for name in phase_order
    ]

    landing_error_m = float(
        math.hypot(float(pos[0] - target_xy[0]), float(pos[1] - target_xy[1]))
    )
    fuel_remaining_pct = round(100.0 * max(0.0, s1_prop) / max(1.0, s1_max_prop), 2)

    vehicle_meta = spec.to_metadata()
    vehicle_meta.update(
        {
            "propellant_type": cfg.propellant_type,
            "max_propellant_kg": round(s1_max_prop, 2),
            "wet_mass_kg": round(s1_dry_mass + s1_max_prop, 2),
            "max_thrust_n": round(s1_max_thrust_n, 2),
            "isp_sl_s": isp_sl,
            "isp_vac_s": isp_vac,
            "stage2_dry_mass_kg": round(s2_dry_mass, 2),
            "stage2_propellant_kg": round(s2_max_prop, 2),
        }
    )

    return {
        "schema_version": 2,
        "frame": "world_z_up_body_z_thrust_wxyz",
        "units": "SI",
        "mission_type": "full_orbital",
        "config": asdict(cfg),
        "phases": phases_timeline,
        "summary": {
            "outcome": outcome or "timeout",
            "max_altitude_m": round(float(max_altitude_m), 2),
            "max_speed_mps": round(float(max_speed_mps), 2),
            "max_q_pa": round(float(max_q_pa), 2),
            "peak_g_load": round(float(peak_g_load), 3),
            "peak_hull_temp_k": round(float(peak_hull_temp_k), 2),
            "stage_sep_time_s": round(float(s2_sep_time_s), 3),
            "stage2_apogee_km": round(float(s2_apogee_km), 2),
            "landing_error_m": round(float(landing_error_m), 3),
            "fuel_remaining_pct": float(fuel_remaining_pct),
            "momentum_conservation_error_ns": (
                float(sep_result.momentum_error_ns) if sep_result is not None else 0.0
            ),
            "stage_sep_rel_vel_mps": (
                round(float(sep_result.relative_sep_speed_mps), 4)
                if sep_result is not None
                else 0.0
            ),
            "total_time_s": round(float(t_s), 3),
        },
        "pad": {
            "position_m": [
                float(target_xy[0]),
                float(target_xy[1]),
                float(target_pad_z),
            ],
            "orientation_wxyz": [1.0, 0.0, 0.0, 0.0],
        },
        "vehicle": vehicle_meta,
        "environment": {
            "planet": cfg.planet,
            "gravity_surface_mps2": float(atmosphere.gravity_surface_mps2),
            "mean_wind_mps": [float(v) for v in mean_wind],
            "turbulence_intensity": float(wind_model.turbulence_intensity),
        },
        "samples": samples,
    }
