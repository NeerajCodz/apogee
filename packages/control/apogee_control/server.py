"""Thread-safe HTTP backend server for APOGEE Live Simulation, Guidance, RL Zoo & X-Ray Studio.

Serves:
- Multi-app static UIs (`/`, `/apogee/`, `/launch-tower/`, `/policy-xray/`, `/vehicle-lab/`, `/flight-forensics/`, `/fleet-arena/`, `/mission-planner/`, `/wind-tunnel/`, `/rl-lab/`, `/viewer/`)
- `GET  /api/health`
- `GET  /api/presets`
- `GET  /api/scenarios`
- `GET  /api/zoo/benchmark`
- `GET  /api/sim/stream?session_id=...&hz=20&max_frames=600` (real-time SSE)
- `POST /api/sim/reset`
- `POST /api/sim/step`
- `POST /api/sim/fault`
- `POST /api/sim/sensor_fault`
- `POST /api/sim/rollout`
- `POST /api/sim/evaluate`
- `POST /api/xray/inspect`
- `POST /api/staging/run`
- `POST /api/tower/catch`
- `POST /api/dual/run`
- `POST /api/guidance/trajectory`
- `POST /api/arena/compare`
- `POST /api/vehicle/design`
- `POST /api/forensics/analyze`
- `POST /api/montecarlo/run`
- `POST /api/train/start`
- `GET  /api/train/status?job_id=...`
- `POST /api/wind-tunnel/analyze`

Uses only Python 3.12 stdlib (`http.server`, `threading`, `json`, `mimetypes`, `urllib.parse`)
plus APOGEE's existing project packages.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import mimetypes
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse
from uuid import uuid4

import gymnasium as gym
import numpy as np
from apogee_aerodynamics import (
    AerodynamicsModel,
    AtmosphereModel,
    list_planet_presets,
)
from apogee_guidance import AdaptiveMPCController, GFOLDGuidance, plan_trajectory
from apogee_material import (
    build_vehicle_spec,
    list_engine_cluster_presets,
    list_hull_presets,
)
from apogee_physics import compute_mass_properties
from apogee_vehicle_lab import (
    VEHICLE_PRESETS,
    design_vehicle,
    get_propellant_spec,
    list_propellant_specs,
    list_vehicle_presets,
    run_monte_carlo,
)

import apogee.envs  # noqa: F401 - ensure Apogee/RealisticRocketLanding-v1 is registered
from apogee.envs import realistic_rocket as _rr_mod
from apogee.telemetry.v2 import build_recording_v2, build_sample_v2
from apogee_control.policy_xray import inspect_policy_step
from apogee_control.realistic_controller import (
    ACTION_DIM,
    OBS_DIM,
    RealisticAutopilot,
    load_realistic_config,
    tilt_angle_rad,
)
from apogee_control.realistic_train import (
    REALISTIC_ENV_ID,
    RealisticPolicy,
    RealisticTrainConfig,
    evaluate_policy_on_env,
    find_bundled_checkpoint,
    list_realistic_checkpoints,
    load_realistic_policy,
    train_realistic,
)
from apogee_control.rl_zoo import (
    canonical_zoo_name,
    find_zoo_checkpoint,
    is_zoo_policy,
    list_zoo_checkpoints,
    load_zoo_benchmark,
)

SERVER_VERSION = "4.0"
MAX_REQUEST_BYTES = 4_194_304
MAX_SESSIONS = 16
MAX_STEP_BATCH = 250
MAX_SESSION_HISTORY = 5000
MAX_SSE_FRAMES = 3000
SUPPORTED_POLICIES = (
    "rl",
    "rl_ppo",
    "rl_sac",
    "rl_td3",
    "gfold",
    "mpc",
    "autopilot",
    "manual",
    "random",
)
SUPPORTED_FAULTS = ("engine_out", "gust_impulse")
SUPPORTED_SENSOR_FAULTS = ("gps_blackout", "imu_spike", "restore")

SCENARIO_PRESETS: tuple[dict[str, Any], ...] = (
    {
        "key": "debug",
        "name": "Calm Pad Descent",
        "description": "Zero-wind centered vertical descent for baseline verification and tuning.",
        "defaults": {
            "planet": "earth",
            "material_preset": "al_li_2195",
            "propellant_fraction": 0.85,
            "wind_speed_mps": 0.0,
            "wind_dir_deg": 0.0,
            "turbulence": 0.0,
            "initial_pos_m": [0.0, 0.0, 44.0],
            "initial_vel_mps": [0.0, 0.0, -5.0],
            "initial_tilt_deg": 0.0,
            "pad_mode": "fixed",
            "engine_cluster": 1,
            "sensor_noise": False,
        },
    },
    {
        "key": "windy",
        "name": "Crosswind Gust Landing",
        "description": "Off-axis booster approach with strong crosswind shear and stochastic gusts.",
        "defaults": {
            "planet": "earth",
            "material_preset": "al_li_2195",
            "propellant_fraction": 0.85,
            "wind_speed_mps": 8.5,
            "wind_dir_deg": 35.0,
            "turbulence": 2.0,
            "initial_pos_m": [8.0, -6.0, 56.0],
            "initial_vel_mps": [-1.8, 1.2, -7.5],
            "initial_tilt_deg": 5.0,
            "pad_mode": "fixed",
            "engine_cluster": 3,
            "sensor_noise": False,
        },
    },
    {
        "key": "hover_slam",
        "name": "Hover-Slam Suicide Burn",
        "description": "High-energy steep descent requiring aggressive late-braking thrust.",
        "defaults": {
            "planet": "earth",
            "material_preset": "al_li_2195",
            "propellant_fraction": 0.80,
            "wind_speed_mps": 3.5,
            "wind_dir_deg": 20.0,
            "turbulence": 0.5,
            "initial_pos_m": [7.0, -5.0, 72.0],
            "initial_vel_mps": [-1.5, 1.0, -16.5],
            "initial_tilt_deg": 4.0,
            "pad_mode": "fixed",
            "engine_cluster": 3,
            "sensor_noise": False,
        },
    },
    {
        "key": "droneship",
        "name": "Offshore Drone Ship (ASDS)",
        "description": "Autonomous ocean barge landing with multi-harmonic swell heave, pitch, and roll.",
        "defaults": {
            "planet": "earth",
            "material_preset": "al_li_2195",
            "propellant_fraction": 0.85,
            "wind_speed_mps": 6.5,
            "wind_dir_deg": 60.0,
            "turbulence": 1.2,
            "initial_pos_m": [7.0, -5.0, 58.0],
            "initial_vel_mps": [-1.5, 1.0, -7.0],
            "initial_tilt_deg": 4.0,
            "pad_mode": "droneship",
            "engine_cluster": 3,
            "sensor_noise": False,
        },
    },
    {
        "key": "engine_out",
        "name": "Mid-Flight Engine-Out Recovery",
        "description": "Multi-engine Octaweb descent with an off-center engine failure mid-burn.",
        "defaults": {
            "planet": "earth",
            "material_preset": "al_li_2195",
            "propellant_fraction": 0.88,
            "wind_speed_mps": 4.5,
            "wind_dir_deg": 40.0,
            "turbulence": 0.6,
            "initial_pos_m": [6.0, -4.0, 60.0],
            "initial_vel_mps": [-1.2, 0.8, -8.0],
            "initial_tilt_deg": 3.5,
            "pad_mode": "fixed",
            "engine_cluster": 9,
            "engine_out_time_s": 2.5,
            "sensor_noise": False,
        },
    },
    {
        "key": "reentry_burn",
        "name": "High-Altitude Reentry Burn",
        "description": "High-speed upper-atmosphere entry burn with elevated dynamic pressure and aero-heating.",
        "defaults": {
            "planet": "earth",
            "material_preset": "steel_304l",
            "propellant_fraction": 0.90,
            "wind_speed_mps": 6.0,
            "wind_dir_deg": 15.0,
            "turbulence": 1.0,
            "initial_pos_m": [14.0, -8.0, 115.0],
            "initial_vel_mps": [-4.0, 2.0, -28.0],
            "initial_tilt_deg": 6.0,
            "pad_mode": "fixed",
            "engine_cluster": 9,
            "sensor_noise": False,
        },
    },
    {
        "key": "mars",
        "name": "Mars Powered Descent",
        "description": "Thin CO2 atmosphere and 3.72 m/s^2 gravity requiring pulsed propulsive landing.",
        "defaults": {
            "planet": "mars",
            "material_preset": "carbon_composite",
            "propellant_fraction": 0.85,
            "wind_speed_mps": 5.0,
            "wind_dir_deg": 90.0,
            "turbulence": 0.4,
            "initial_pos_m": [6.0, -4.0, 55.0],
            "initial_vel_mps": [-1.0, 0.8, -6.5],
            "initial_tilt_deg": 3.0,
            "pad_mode": "fixed",
            "engine_cluster": 3,
            "sensor_noise": False,
        },
    },
    {
        "key": "moon",
        "name": "Lunar Vacuum Landing",
        "description": "Zero-atmosphere 1.625 m/s^2 gravity requiring precision pulsed descent.",
        "defaults": {
            "planet": "moon",
            "material_preset": "carbon_composite",
            "propellant_fraction": 0.82,
            "wind_speed_mps": 0.0,
            "wind_dir_deg": 0.0,
            "turbulence": 0.0,
            "initial_pos_m": [5.0, -4.0, 52.0],
            "initial_vel_mps": [-0.8, 0.6, -5.0],
            "initial_tilt_deg": 2.5,
            "pad_mode": "fixed",
            "engine_cluster": 1,
            "sensor_noise": False,
        },
    },
    {
        "key": "sensor_noisy",
        "name": "Noisy IMU & Radar Altimeter",
        "description": "Crosswind landing with realistic IMU gyroscope/accelerometer noise and radar latency.",
        "defaults": {
            "planet": "earth",
            "material_preset": "al_li_2195",
            "propellant_fraction": 0.85,
            "wind_speed_mps": 5.0,
            "wind_dir_deg": 50.0,
            "turbulence": 0.8,
            "initial_pos_m": [6.0, -5.0, 55.0],
            "initial_vel_mps": [-1.2, 0.9, -6.5],
            "initial_tilt_deg": 4.0,
            "pad_mode": "fixed",
            "engine_cluster": 3,
            "sensor_noise": True,
        },
    },
    {
        "key": "ekf_navigation",
        "name": "Closed-Loop ES-EKF Sensor Fusion",
        "description": "15-state Error-State EKF fusing noisy 6-DOF IMU, radar altimeter, and GPS beacon.",
        "defaults": {
            "planet": "earth",
            "material_preset": "al_li_2195",
            "propellant_type": "methalox",
            "propellant_fraction": 0.85,
            "wind_speed_mps": 5.5,
            "wind_dir_deg": 45.0,
            "turbulence": 0.4,
            "initial_pos_m": [6.0, -5.0, 55.0],
            "initial_vel_mps": [-1.2, 0.9, -6.5],
            "initial_tilt_deg": 4.0,
            "pad_mode": "fixed",
            "engine_cluster": 3,
            "sensor_noise": True,
            "use_ekf": True,
        },
    },
)

_SCENARIO_BY_KEY: dict[str, dict[str, Any]] = {s["key"]: s for s in SCENARIO_PRESETS}


def list_scenarios() -> list[dict[str, Any]]:
    """Return all supported Phase 2 simulation scenarios with descriptions and defaults."""
    return [dict(s) for s in SCENARIO_PRESETS]


def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "configs" / "realistic.json").exists():
            return parent
    return here.parents[3]


def _finite_float(
    value: Any, name: str, *, lo: float | None = None, hi: float | None = None
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be a finite number")
    if lo is not None and val < lo:
        raise ValueError(f"{name} must be >= {lo}")
    if hi is not None and val > hi:
        raise ValueError(f"{name} must be <= {hi}")
    return val


def _finite_vec(value: Any, length: int, name: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f"{name} must be a list of {length} numbers")
    return [_finite_float(v, f"{name}[{i}]") for i, v in enumerate(value)]


def _parse_reset_payload(
    payload: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate reset/rollout parameters and return (env_kwargs, reset_options)."""
    defaults = dict(load_realistic_config().get("environment_defaults", {}))
    scenario_key = payload.get("scenario")
    if scenario_key is not None:
        scenario_str = str(scenario_key).lower()
        if scenario_str in _SCENARIO_BY_KEY:
            defaults.update(_SCENARIO_BY_KEY[scenario_str]["defaults"])
    else:
        scenario_str = None

    planet = str(payload.get("planet", defaults.get("planet", "earth")))
    material_preset = str(
        payload.get("material_preset", defaults.get("material_preset", "al_li_2195"))
    )
    prop_frac = _finite_float(
        payload.get("propellant_fraction", defaults.get("propellant_fraction", 0.85)),
        "propellant_fraction",
        lo=0.0,
        hi=1.0,
    )
    gravity = payload.get("gravity_mps2")
    gravity_val = (
        None
        if gravity is None
        else _finite_float(gravity, "gravity_mps2", lo=0.1, hi=50.0)
    )

    wind_speed = _finite_float(
        payload.get("wind_speed_mps", defaults.get("wind_speed_mps", 4.0)),
        "wind_speed_mps",
        lo=0.0,
        hi=100.0,
    )
    wind_dir_deg = _finite_float(
        payload.get("wind_dir_deg", defaults.get("wind_dir_deg", 45.0)),
        "wind_dir_deg",
        lo=-360.0,
        hi=360.0,
    )
    wind_rad = math.radians(wind_dir_deg)
    mean_wind = [
        wind_speed * math.cos(wind_rad),
        wind_speed * math.sin(wind_rad),
        0.0,
    ]
    turbulence = _finite_float(
        payload.get("turbulence", defaults.get("turbulence", 0.25)),
        "turbulence",
        lo=0.0,
        hi=25.0,
    )
    max_seconds = _finite_float(
        payload.get("max_seconds", 45.0),
        "max_seconds",
        lo=1.0,
        hi=180.0,
    )

    reset_opts: dict[str, Any] = {
        "planet": planet,
        "material_preset": material_preset,
        "propellant_fraction": prop_frac,
        "mean_wind_mps": mean_wind,
        "turbulence_intensity": turbulence,
    }
    if gravity_val is not None:
        reset_opts["gravity_mps2"] = gravity_val

    if "initial_pos_m" in payload and payload["initial_pos_m"] is not None:
        reset_opts["position"] = _finite_vec(
            payload["initial_pos_m"], 3, "initial_pos_m"
        )
    else:
        reset_opts["position"] = list(defaults.get("initial_pos_m", [6.0, -4.0, 55.0]))

    if "initial_vel_mps" in payload and payload["initial_vel_mps"] is not None:
        reset_opts["velocity"] = _finite_vec(
            payload["initial_vel_mps"], 3, "initial_vel_mps"
        )
    else:
        reset_opts["velocity"] = list(
            defaults.get("initial_vel_mps", [-1.2, 0.8, -6.0])
        )

    if "initial_tilt_deg" in payload and payload["initial_tilt_deg"] is not None:
        tilt_val = payload["initial_tilt_deg"]
        if isinstance(tilt_val, (list, tuple)):
            t_vec = _finite_vec(tilt_val, 3, "initial_tilt_deg")
            reset_opts["attitude"] = [math.radians(v) for v in t_vec]
        else:
            t_rad = math.radians(
                _finite_float(tilt_val, "initial_tilt_deg", lo=-60.0, hi=60.0)
            )
            reset_opts["attitude"] = [t_rad, -0.5 * t_rad, 0.0]
    else:
        t_rad = math.radians(float(defaults.get("initial_tilt_deg", 4.0)))
        reset_opts["attitude"] = [t_rad, -0.5 * t_rad, 0.0]

    env_scenarios = set(getattr(_rr_mod, "_SCENARIOS", ()))
    env_allowed_opts = set(getattr(_rr_mod, "_ALLOWED_OPTIONS", ()))
    env_init_params = set(
        inspect.signature(_rr_mod.RealisticRocketLandingEnv.__init__).parameters
    )

    if scenario_str is not None and scenario_str in env_scenarios:
        reset_opts["scenario"] = scenario_str

    env_kwargs: dict[str, Any] = {
        "planet": planet,
        "gravity_mps2": gravity_val,
        "material_preset": material_preset,
        "propellant_fraction": prop_frac,
        "mean_wind_mps": tuple(mean_wind),
        "turbulence_intensity": turbulence,
        "max_seconds": max_seconds,
    }

    # Validate optional Phase 3 propellant_type (kerolox / methalox)
    propellant_type = str(
        payload.get("propellant_type", defaults.get("propellant_type", "kerolox"))
    ).lower()
    get_propellant_spec(propellant_type)

    # Forward Phase 2/3 physics options automatically when supported by the live env.
    for opt_name in (
        "pad_mode",
        "engine_cluster",
        "engine_out_time_s",
        "engine_out_index",
        "droneship_sea_state",
        "sensor_noise",
        "sensor_latency_steps",
        "enable_slosh",
        "use_ekf",
        "propellant_type",
    ):
        val = payload.get(opt_name, defaults.get(opt_name))
        if val is None:
            continue
        if opt_name in env_init_params:
            env_kwargs[opt_name] = val
        if opt_name in env_allowed_opts:
            reset_opts[opt_name] = val

    return env_kwargs, reset_opts


def _sample_from_env(
    obs: np.ndarray,
    info: dict[str, Any],
    *,
    action: np.ndarray | None = None,
) -> dict[str, Any]:
    return build_sample_v2(
        time_s=float(info.get("time", 0.0)),
        position_m=obs[0:3].tolist(),
        orientation_wxyz=obs[6:10].tolist(),
        physics=info["physics"],
        action=None if action is None else np.asarray(action, dtype=float).tolist(),
        outcome=info.get("outcome"),
        pad=info.get("pad"),
    )


def compute_wind_tunnel_analysis(payload: dict[str, Any]) -> dict[str, Any]:
    """Run real APOGEE material, mass/CoM/inertia, atmosphere, and aero polar analysis."""
    material_preset = str(payload.get("material_preset", "al_li_2195"))
    planet = str(payload.get("planet", "earth"))
    prop_frac = _finite_float(
        payload.get("propellant_fraction", 0.5),
        "propellant_fraction",
        lo=0.0,
        hi=1.0,
    )
    aoa_deg = _finite_float(payload.get("aoa_deg", 8.0), "aoa_deg", lo=-45.0, hi=45.0)
    airspeed_mps = _finite_float(
        payload.get("airspeed_mps", 65.0), "airspeed_mps", lo=0.0, hi=500.0
    )
    altitude_m = _finite_float(
        payload.get("altitude_m", 1000.0), "altitude_m", lo=0.0, hi=100_000.0
    )
    grid_fin_deg = _finite_float(
        payload.get("grid_fin_deg", 0.0), "grid_fin_deg", lo=-30.0, hi=30.0
    )

    spec = build_vehicle_spec(material_preset)
    lox_kg = spec.lox_tank.max_propellant_kg * prop_frac
    rp1_kg = spec.rp1_tank.max_propellant_kg * prop_frac
    mp = compute_mass_properties(spec, lox_kg, rp1_kg)
    atmo_model = AtmosphereModel(planet)
    atmo = atmo_model.sample(altitude_m)
    aero = AerodynamicsModel(spec)

    def _eval_aoa(alpha_deg: float) -> dict[str, float]:
        alpha_rad = math.radians(alpha_deg)
        # Retrograde descent airflow: air approaches from below (-Z) and +X at angle alpha.
        # In body frame, relative velocity v_rel = v_body - v_wind = [V sin(alpha), 0, -V cos(alpha)].
        v_rel = np.array(
            [
                airspeed_mps * math.sin(alpha_rad),
                0.0,
                -airspeed_mps * math.cos(alpha_rad),
            ],
            dtype=np.float64,
        )
        out = aero.compute(
            vel_world_mps=v_rel,
            ang_vel_body_radps=np.zeros(3, dtype=np.float64),
            rot_body_to_world=np.eye(3, dtype=np.float64),
            wind_world_mps=np.zeros(3, dtype=np.float64),
            atmo=atmo,
            com_body_m=mp.com_body_m,
            leg_deploy=0.0,
        )
        # Grid fin control deflection generates extra lateral force & pitching moment at grid_fin_z_m.
        fin_rad = math.radians(grid_fin_deg)
        f_fin_ctrl_x = (
            out.dynamic_pressure_pa
            * spec.grid_fin_area_m2
            * aero.cn_grid_fins
            * math.sin(fin_rad)
        )
        fin_arm = spec.grid_fin_z_m - float(mp.com_body_m[2])
        tau_fin_ctrl_y = fin_arm * f_fin_ctrl_x

        fx = float(out.force_body_n[0]) + f_fin_ctrl_x
        fz = float(out.force_body_n[2])
        # Project total aero force onto wind-axis Drag (opposing v_rel) and Lift (normal to v_rel).
        drag_n = -fx * math.sin(alpha_rad) + fz * math.cos(alpha_rad)
        lift_n = fx * math.cos(alpha_rad) + fz * math.sin(alpha_rad)
        pitch_nm = float(out.torque_body_nm[1]) + tau_fin_ctrl_y

        q_ref = max(1e-6, out.dynamic_pressure_pa * spec.reference_area_m2)
        cd = drag_n / q_ref if out.dynamic_pressure_pa > 1e-6 else 0.0
        cl = lift_n / q_ref if out.dynamic_pressure_pa > 1e-6 else 0.0
        cm = (
            pitch_nm / (q_ref * spec.hull_length_m)
            if out.dynamic_pressure_pa > 1e-6
            else 0.0
        )
        return {
            "aoa_deg": round(alpha_deg, 2),
            "drag_n": round(drag_n, 3),
            "lift_n": round(lift_n, 3),
            "pitching_moment_nm": round(pitch_nm, 3),
            "cd": round(cd, 4),
            "cl": round(cl, 4),
            "cm": round(cm, 4),
            "cop_z_m": float(out.cop_body_m[2]),
            "dynamic_pressure_pa": float(out.dynamic_pressure_pa),
            "mach": float(out.mach),
        }

    point = _eval_aoa(aoa_deg)
    polar_sweep = [
        {
            "aoa_deg": s["aoa_deg"],
            "cd": s["cd"],
            "cl": s["cl"],
            "cm": s["cm"],
            "drag_n": s["drag_n"],
            "lift_n": s["lift_n"],
            "pitching_moment_nm": s["pitching_moment_nm"],
        }
        for s in (_eval_aoa(float(a)) for a in range(-30, 35, 5))
    ]

    com_z = float(mp.com_body_m[2])
    cop_z = float(point["cop_z_m"])
    # For tail-first retrograde descent, CoP above CoM (cop_z > com_z) is aerodynamically stable.
    static_margin_m = cop_z - com_z

    return {
        "material_preset": spec.material_preset,
        "planet": atmo_model.planet.key,
        "mass_kg": round(mp.total_mass_kg, 3),
        "dry_mass_kg": round(mp.dry_mass_kg, 3),
        "propellant_kg": round(mp.propellant_mass_kg, 3),
        "com_z_m": round(com_z, 4),
        "cop_z_m": round(cop_z, 4),
        "static_margin_m": round(static_margin_m, 4),
        "inertia_diag_kgm2": [round(float(v), 2) for v in mp.inertia_diag_kgm2],
        "air_density_kgm3": round(atmo.density_kgm3, 6),
        "dynamic_pressure_pa": round(point["dynamic_pressure_pa"], 3),
        "mach": round(point["mach"], 4),
        "drag_n": point["drag_n"],
        "lift_n": point["lift_n"],
        "pitching_moment_nm": point["pitching_moment_nm"],
        "cd": point["cd"],
        "cl": point["cl"],
        "cm": point["cm"],
        "polar_sweep": polar_sweep,
    }


def compute_guidance_trajectory(payload: dict[str, Any]) -> dict[str, Any]:
    """Compute a fuel-optimal G-FOLD powered-descent trajectory for Mission Planner / HUD."""
    planet = str(payload.get("planet", "earth"))
    gravity_raw = payload.get("gravity_mps2")
    gravity_val = (
        None
        if gravity_raw is None
        else _finite_float(gravity_raw, "gravity_mps2", lo=0.1, hi=50.0)
    )
    material_preset = str(payload.get("material_preset", "al_li_2195"))
    spec = build_vehicle_spec(material_preset)

    state_in = payload.get("state")
    if isinstance(state_in, dict):
        state: dict[str, Any] = dict(state_in)
    else:
        pos = _finite_vec(
            payload.get("initial_pos_m", payload.get("position_m", [12.0, -6.0, 65.0])),
            3,
            "initial_pos_m",
        )
        vel = _finite_vec(
            payload.get(
                "initial_vel_mps", payload.get("velocity_mps", [-2.0, 1.0, -9.0])
            ),
            3,
            "initial_vel_mps",
        )
        prop_frac = _finite_float(
            payload.get("propellant_fraction", 0.85),
            "propellant_fraction",
            lo=0.0,
            hi=1.0,
        )
        if "wind_mps" in payload and payload["wind_mps"] is not None:
            wind = _finite_vec(payload["wind_mps"], 3, "wind_mps")
        else:
            w_spd = _finite_float(
                payload.get("wind_speed_mps", 0.0), "wind_speed_mps", lo=0.0, hi=100.0
            )
            w_dir = math.radians(
                _finite_float(
                    payload.get("wind_dir_deg", 0.0),
                    "wind_dir_deg",
                    lo=-360.0,
                    hi=360.0,
                )
            )
            wind = [w_spd * math.cos(w_dir), w_spd * math.sin(w_dir), 0.0]
        state = {
            "position_m": pos,
            "velocity_mps": vel,
            "propellant_fraction": prop_frac,
            "wind_mps": wind,
        }

    target_pad = payload.get("target_pad")
    if target_pad is None and ("pad_pos_m" in payload or "pad_vel_mps" in payload):
        target_pad = {
            "position_m": _finite_vec(
                payload.get("pad_pos_m", [0.0, 0.0, 0.0]), 3, "pad_pos_m"
            ),
            "velocity_mps": _finite_vec(
                payload.get("pad_vel_mps", [0.0, 0.0, 0.0]), 3, "pad_vel_mps"
            ),
        }

    glide_slope_deg = payload.get("glide_slope_deg")
    gs_val = (
        None
        if glide_slope_deg is None
        else _finite_float(glide_slope_deg, "glide_slope_deg", lo=0.0, hi=60.0)
    )
    max_tilt_deg = payload.get("max_tilt_deg")
    tilt_val = (
        None
        if max_tilt_deg is None
        else _finite_float(max_tilt_deg, "max_tilt_deg", lo=2.0, hi=60.0)
    )
    avail_thrust_frac = _finite_float(
        payload.get("available_thrust_fraction", 1.0),
        "available_thrust_fraction",
        lo=0.1,
        hi=1.0,
    )
    n_steps_raw = payload.get("n_steps")
    n_steps = (
        None
        if n_steps_raw is None
        else int(_finite_float(n_steps_raw, "n_steps", lo=8, hi=200))
    )

    return plan_trajectory(
        state=state,
        target_pad=target_pad,
        vehicle_spec=spec,
        planet=planet,
        gravity_mps2=gravity_val,
        glide_slope_deg=gs_val,
        max_tilt_deg=tilt_val,
        available_thrust_fraction=avail_thrust_frac,
        n_steps=n_steps,
    )


def compute_vehicle_design(payload: dict[str, Any]) -> dict[str, Any]:
    """Design a custom parametric rocket via `apogee_vehicle_lab.design_vehicle`."""
    params: dict[str, Any] = {}
    preset_key = payload.get("preset")
    if preset_key is not None:
        key = str(preset_key).strip().lower()
        if key not in VEHICLE_PRESETS:
            raise ValueError(
                f"unknown vehicle preset {preset_key!r}; expected one of {sorted(VEHICLE_PRESETS)}"
            )
        from dataclasses import asdict

        params.update(asdict(VEHICLE_PRESETS[key]))
    for k, v in payload.items():
        if k != "preset" and v is not None:
            params[k] = v
    return design_vehicle(params)


def compute_flight_forensics(
    recording: dict[str, Any], *, include_csv: bool = False
) -> dict[str, Any]:
    """Run post-flight physics conservation & delta-v loss forensics via `apogee_telemetry`."""
    from apogee_telemetry import analyze_flight, export_csv

    report = analyze_flight(recording)
    if include_csv:
        report = dict(report)
        report["csv"] = export_csv(recording)
    return report


def run_staging_mission_request(payload: dict[str, Any]) -> dict[str, Any]:
    """Execute a 6-phase orbital booster staging mission via `apogee_staging`."""
    try:
        from apogee_staging import FullMissionConfig, run_full_mission
    except ImportError as exc:
        raise RuntimeError(f"apogee_staging package not installed: {exc}") from exc

    if not payload:
        return run_full_mission()
    allowed = set(FullMissionConfig.__dataclass_fields__.keys())
    clean = {k: v for k, v in payload.items() if k in allowed and v is not None}
    cfg = FullMissionConfig(**clean)
    return run_full_mission(cfg)


def run_tower_catch_request(payload: dict[str, Any]) -> dict[str, Any]:
    """Execute a Mechazilla articulated chopsticks catch mission via `apogee_catch_tower`."""
    try:
        from apogee_catch_tower import CatchTowerConfig, run_catch_tower_mission
    except ImportError as exc:
        raise RuntimeError(f"apogee_catch_tower package not installed: {exc}") from exc

    if not payload:
        return run_catch_tower_mission()
    allowed = set(CatchTowerConfig.__dataclass_fields__.keys())
    clean = {k: v for k, v in payload.items() if k in allowed and v is not None}
    return run_catch_tower_mission(clean or None)


def run_dual_booster_request(payload: dict[str, Any]) -> dict[str, Any]:
    """Execute a Falcon-Heavy dual-booster synchronized landing via `apogee_catch_tower`."""
    try:
        from apogee_catch_tower import DualBoosterConfig, run_dual_booster_mission
    except ImportError as exc:
        raise RuntimeError(f"apogee_catch_tower package not installed: {exc}") from exc

    if not payload:
        return run_dual_booster_mission()
    allowed = set(DualBoosterConfig.__dataclass_fields__.keys())
    clean = {k: v for k, v in payload.items() if k in allowed and v is not None}
    return run_dual_booster_mission(clean or None)


@dataclass
class _SimSession:
    session_id: str
    env: gym.Env
    autopilot: RealisticAutopilot
    gfold: GFOLDGuidance
    mpc: AdaptiveMPCController
    policy_name: str
    rl_policy: RealisticPolicy | None
    last_obs: np.ndarray
    last_info: dict[str, Any]
    rl_policy_key: str | None = None
    done: bool = False
    outcome: str | None = None
    vehicle: dict[str, Any] = field(default_factory=dict)
    environment: dict[str, Any] = field(default_factory=dict)
    samples: list[dict[str, Any]] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)


class SimSessionManager:
    """Thread-safe bounded LRU manager for active live MuJoCo simulation sessions."""

    def __init__(
        self,
        *,
        max_sessions: int = MAX_SESSIONS,
        runs_dir: Path | None = None,
        repo_root: Path | None = None,
    ) -> None:
        self.max_sessions = max(1, int(max_sessions))
        self.repo_root = Path(repo_root) if repo_root is not None else _repo_root()
        self.runs_dir = runs_dir or (self.repo_root / "runs" / "realistic")
        self._sessions: OrderedDict[str, _SimSession] = OrderedDict()
        self._lock = threading.Lock()
        self._policy_cache: dict[str, RealisticPolicy] = {}

    def _resolve_rl_policy(
        self,
        checkpoint_path: str | None,
        *,
        policy_name: str = "rl",
    ) -> RealisticPolicy | None:
        if checkpoint_path:
            key = str(Path(checkpoint_path).resolve())
        elif policy_name in ("rl_ppo", "rl_sac", "rl_td3"):
            zoo_dir = find_zoo_checkpoint(policy_name, repo_root=self.repo_root)
            if zoo_dir is None:
                return None
            key = str(zoo_dir.resolve())
        else:
            ckpts = list_realistic_checkpoints(
                self.runs_dir, include_bundled=True, repo_root=self.repo_root
            )
            if not ckpts:
                bundled = find_bundled_checkpoint(self.repo_root)
                if bundled is None:
                    return None
                key = str(bundled.resolve())
            else:
                key = str(Path(ckpts[0]["path"]).resolve())
        with self._lock:
            cached = self._policy_cache.get(key)
        if cached is None:
            loaded = load_realistic_policy(key)
            with self._lock:
                self._policy_cache[key] = loaded
            return loaded
        return cached

    def inspect_xray(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Inspect live hidden activations and autograd Jacobian for a zoo policy."""
        session_id = payload.get("session_id")
        raw_obs = payload.get("obs")
        ckpt_path = payload.get("checkpoint_path")
        policy_arg = payload.get("policy")

        obs_arr: np.ndarray
        resolved_policy_name: str
        if session_id is not None and raw_obs is None:
            sid = str(session_id)
            with self._lock:
                session = self._sessions.get(sid)
                if session is None:
                    raise KeyError(f"unknown session_id: {sid}")
                self._sessions.move_to_end(sid)
            with session.lock:
                obs_arr = np.asarray(session.last_obs, dtype=np.float32).copy()
                if policy_arg is not None:
                    resolved_policy_name = str(policy_arg).lower()
                elif is_zoo_policy(session.policy_name):
                    resolved_policy_name = session.policy_name
                else:
                    resolved_policy_name = "rl_ppo"
        elif raw_obs is not None:
            obs_vec = _finite_vec(raw_obs, OBS_DIM, "obs")
            obs_arr = np.asarray(obs_vec, dtype=np.float32)
            resolved_policy_name = str(policy_arg or "rl_ppo").lower()
        else:
            raise ValueError("either 'obs' (22 floats) or 'session_id' is required")

        if ckpt_path is None:
            canonical = canonical_zoo_name(resolved_policy_name)
        else:
            canonical = resolved_policy_name

        rl_policy = self._resolve_rl_policy(ckpt_path, policy_name=canonical)
        if rl_policy is None:
            raise ValueError(
                f"no trained RL checkpoint available for policy {canonical!r}"
            )
        top_k = int(_finite_float(payload.get("top_k", 16), "top_k", lo=4, hi=64))
        result = inspect_policy_step(rl_policy, obs_arr, top_k=top_k)
        result["policy"] = canonical
        if session_id is not None:
            result["session_id"] = str(session_id)
        return result

    def has_session(self, session_id: str) -> bool:
        with self._lock:
            return session_id in self._sessions

    def create_session(self, payload: dict[str, Any]) -> dict[str, Any]:
        env_kwargs, reset_opts = _parse_reset_payload(payload)
        policy_name = str(payload.get("policy", "autopilot")).lower()
        if policy_name not in SUPPORTED_POLICIES:
            raise ValueError(f"policy must be one of {SUPPORTED_POLICIES}")
        seed = payload.get("seed")
        seed_int = None if seed is None else int(_finite_float(seed, "seed"))
        ckpt_path = payload.get("checkpoint_path")

        rl_policy = None
        rl_policy_key = None
        if is_zoo_policy(policy_name):
            rl_policy = self._resolve_rl_policy(ckpt_path, policy_name=policy_name)
            if rl_policy is None:
                raise ValueError(
                    f"no trained RL checkpoint available for {policy_name!r}; train one or provide checkpoint_path"
                )
            rl_policy_key = ckpt_path or policy_name

        env = gym.make(REALISTIC_ENV_ID, **env_kwargs)
        try:
            obs, info = env.reset(seed=seed_int, options=reset_opts)
            autopilot = RealisticAutopilot.from_env(env)
            autopilot.reset()
            gfold = GFOLDGuidance.from_env(env)
            gfold.reset()
            mpc = AdaptiveMPCController.from_env(env)
            mpc.reset()
            if rl_policy is not None:
                rl_policy.reset(env)
            session_id = uuid4().hex[:12]
            vehicle_meta = dict(info["vehicle"])
            prop_type = str(payload.get("propellant_type", "kerolox")).lower()
            vehicle_meta.setdefault("propellant_type", prop_type)
            env_meta = dict(info["environment"])
            if "use_ekf" in payload:
                env_meta.setdefault("use_ekf", bool(payload["use_ekf"]))
            init_sample = _sample_from_env(obs, info, action=None)
            session = _SimSession(
                session_id=session_id,
                env=env,
                autopilot=autopilot,
                gfold=gfold,
                mpc=mpc,
                policy_name=policy_name,
                rl_policy=rl_policy,
                rl_policy_key=rl_policy_key,
                last_obs=obs,
                last_info=info,
                vehicle=vehicle_meta,
                environment=env_meta,
                samples=[init_sample],
            )
        except Exception:
            env.close()
            raise

        evicted: list[_SimSession] = []
        with self._lock:
            self._sessions[session_id] = session
            self._sessions.move_to_end(session_id)
            while len(self._sessions) > self.max_sessions:
                _, old = self._sessions.popitem(last=False)
                evicted.append(old)
        for old in evicted:
            with old.lock:
                old.env.close()

        return {
            "session_id": session_id,
            "vehicle": session.vehicle,
            "environment": session.environment,
            "sample": init_sample,
        }

    def inject_sensor_fault(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Inject a live sensor/navigation fault (`gps_blackout`, `imu_spike`, or `restore`)."""
        session_id = str(payload.get("session_id", ""))
        if not session_id:
            raise ValueError("session_id is required")
        fault = str(payload.get("fault", "")).lower()
        if fault not in SUPPORTED_SENSOR_FAULTS:
            raise ValueError(f"fault must be one of {SUPPORTED_SENSOR_FAULTS}")

        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                raise KeyError(f"unknown session_id: {session_id}")
            self._sessions.move_to_end(session_id)

        with session.lock:
            raw_env = getattr(session.env, "unwrapped", session.env)
            applied: dict[str, Any] = {"fault": fault}
            if hasattr(raw_env, "inject_sensor_fault"):
                res = raw_env.inject_sensor_fault(fault)
                if isinstance(res, dict):
                    applied.update(res)
                else:
                    applied["result"] = res
            else:
                applied["detail"] = "sensor_fault_not_supported_by_env"
            return {
                "ok": True,
                "session_id": session_id,
                "fault": fault,
                "applied": applied,
                "physics": dict(session.last_info.get("physics", {})),
            }

    def get_session_recording(self, session_id: str) -> dict[str, Any]:
        """Build a Telemetry v2 recording dict from an active session's sample history."""
        if not session_id:
            raise ValueError("session_id is required")
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                raise KeyError(f"unknown session_id: {session_id}")
            self._sessions.move_to_end(session_id)

        with session.lock:
            return build_recording_v2(
                samples=list(session.samples),
                vehicle=dict(session.vehicle),
                environment=dict(session.environment),
            )

    def run_monte_carlo_request(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Execute a Monte Carlo dispersion batch using resolved RL Zoo checkpoint if needed."""
        req = dict(payload)
        policy = str(req.get("policy", "rl")).lower()
        if is_zoo_policy(policy):
            if not req.get("checkpoint_path"):
                rl_pol = self._resolve_rl_policy(None, policy_name=policy)
                if rl_pol is None:
                    raise ValueError(
                        f"no trained RL checkpoint available for {policy!r}"
                    )
                req["checkpoint_path"] = str(rl_pol.run_dir)
            req["policy"] = "rl"
        result = run_monte_carlo(req)
        if is_zoo_policy(policy):
            result["policy"] = policy
        return result

    def inject_fault(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Inject a live mid-flight fault (`engine_out` or `gust_impulse`) into a session."""
        session_id = str(payload.get("session_id", ""))
        if not session_id:
            raise ValueError("session_id is required")
        fault = str(payload.get("fault", "")).lower()
        if fault not in SUPPORTED_FAULTS:
            raise ValueError(f"fault must be one of {SUPPORTED_FAULTS}")

        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                raise KeyError(f"unknown session_id: {session_id}")
            self._sessions.move_to_end(session_id)

        with session.lock:
            raw_env = getattr(session.env, "unwrapped", session.env)
            applied: dict[str, Any] = {"fault": fault}
            if fault == "engine_out":
                eng_raw = payload.get("engine_index")
                eng_idx = (
                    None
                    if eng_raw is None
                    else int(_finite_float(eng_raw, "engine_index", lo=0, hi=8))
                )
                if hasattr(raw_env, "inject_engine_out"):
                    failed_idx = (
                        raw_env.inject_engine_out()
                        if eng_idx is None
                        else raw_env.inject_engine_out(eng_idx)
                    )
                    applied["engine_index"] = int(failed_idx)
                    applied["engine_health"] = list(
                        getattr(raw_env.propulsion, "engine_health", [])
                    )
                else:
                    # Graceful fallback when running against pre-cluster propulsion
                    applied["engine_index"] = 0 if eng_idx is None else eng_idx
                    applied["detail"] = "degraded_thrust_fallback"
                    prop = getattr(raw_env, "propulsion", None)
                    if prop is not None and hasattr(prop, "throttle"):
                        prop.throttle = float(prop.throttle) * 0.72
            else:  # gust_impulse
                gust_raw = payload.get("gust_mps", [12.0, -5.0, 0.0])
                if isinstance(gust_raw, (int, float)) and not isinstance(
                    gust_raw, bool
                ):
                    g_val = _finite_float(gust_raw, "gust_mps", lo=-80.0, hi=80.0)
                    gust_vec = [g_val, 0.0, 0.0]
                else:
                    gust_vec = _finite_vec(gust_raw, 3, "gust_mps")
                if hasattr(raw_env, "inject_gust"):
                    raw_env.inject_gust(tuple(gust_vec))
                else:
                    wind = getattr(raw_env, "wind", None)
                    if wind is not None and hasattr(wind, "mean_wind_world_mps"):
                        wind.mean_wind_world_mps = np.asarray(
                            wind.mean_wind_world_mps, dtype=np.float64
                        ) + np.asarray(gust_vec, dtype=np.float64)
                applied["gust_mps"] = gust_vec

            return {
                "ok": True,
                "session_id": session_id,
                "fault": fault,
                "applied": applied,
                "physics": dict(session.last_info.get("physics", {})),
            }

    def step_session(self, payload: dict[str, Any]) -> dict[str, Any]:
        session_id = str(payload.get("session_id", ""))
        if not session_id:
            raise ValueError("session_id is required")
        steps_raw = payload.get("steps", 1)
        if (
            isinstance(steps_raw, bool)
            or not isinstance(steps_raw, int)
            or not 1 <= steps_raw <= MAX_STEP_BATCH
        ):
            raise ValueError(f"steps must be an integer in [1, {MAX_STEP_BATCH}]")

        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                raise KeyError(f"unknown session_id: {session_id}")
            self._sessions.move_to_end(session_id)

        policy_name = str(payload.get("policy", session.policy_name)).lower()
        if policy_name not in SUPPORTED_POLICIES:
            raise ValueError(f"policy must be one of {SUPPORTED_POLICIES}")
        manual_raw = payload.get("manual_action")
        manual_act: np.ndarray | None = None
        if policy_name == "manual":
            if manual_raw is None:
                manual_act = np.array([-1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            else:
                vec = _finite_vec(manual_raw, ACTION_DIM, "manual_action")
                manual_act = np.clip(np.asarray(vec, dtype=np.float32), -1.0, 1.0)

        ckpt_path = payload.get("checkpoint_path")

        with session.lock:
            session.policy_name = policy_name
            desired_key = ckpt_path or policy_name
            if is_zoo_policy(policy_name) and (
                session.rl_policy is None or session.rl_policy_key != desired_key
            ):
                rl_policy = self._resolve_rl_policy(ckpt_path, policy_name=policy_name)
                if rl_policy is None:
                    raise ValueError(
                        f"no trained RL checkpoint available for {policy_name!r}"
                    )
                rl_policy.reset(session.env)
                session.rl_policy = rl_policy
                session.rl_policy_key = desired_key

            samples: list[dict[str, Any]] = []
            for _ in range(steps_raw):
                if session.done:
                    break
                if policy_name == "autopilot":
                    action = session.autopilot(session.last_obs, info=session.last_info)
                elif policy_name == "gfold":
                    action = session.gfold(session.last_obs, info=session.last_info)
                elif policy_name == "mpc":
                    action = session.mpc(session.last_obs, info=session.last_info)
                elif is_zoo_policy(policy_name) and session.rl_policy is not None:
                    action = session.rl_policy(session.last_obs, info=session.last_info)
                elif policy_name == "manual" and manual_act is not None:
                    action = manual_act
                else:
                    action = session.env.action_space.sample()

                obs, _, terminated, truncated, info = session.env.step(action)
                session.last_obs = obs
                session.last_info = info
                if terminated or truncated:
                    session.done = True
                    session.outcome = str(
                        info.get("outcome") or ("timeout" if truncated else "crashed")
                    )
                sample = _sample_from_env(obs, info, action=action)
                samples.append(sample)
                if len(session.samples) < MAX_SESSION_HISTORY:
                    session.samples.append(sample)

            return {
                "samples": samples,
                "done": session.done,
                "outcome": session.outcome,
            }

    def _run_single_policy_episode(
        self,
        *,
        env_kwargs: dict[str, Any],
        reset_opts: dict[str, Any],
        policy_name: str,
        seed_int: int | None,
        ckpt_path: str | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Run one deterministic episode for a policy and return (recording_v2, metrics)."""
        rl_policy = None
        if is_zoo_policy(policy_name):
            rl_policy = self._resolve_rl_policy(ckpt_path, policy_name=policy_name)
            if rl_policy is None:
                raise ValueError(
                    f"no trained RL checkpoint available for {policy_name!r}"
                )

        env = gym.make(REALISTIC_ENV_ID, **env_kwargs)
        try:
            obs, info = env.reset(seed=seed_int, options=reset_opts)
            vehicle = dict(info["vehicle"])
            environment = dict(info["environment"])
            if policy_name == "autopilot":
                ctrl: Any = RealisticAutopilot.from_env(env)
                ctrl.reset()
            elif policy_name == "gfold":
                ctrl = GFOLDGuidance.from_env(env)
                ctrl.reset()
            elif policy_name == "mpc":
                ctrl = AdaptiveMPCController.from_env(env)
                ctrl.reset()
            elif is_zoo_policy(policy_name) and rl_policy is not None:
                rl_policy.reset(env)
                ctrl = rl_policy
            else:
                ctrl = None
                if seed_int is not None:
                    env.action_space.seed(seed_int + 70_000)

            init_prop_kg = float(info["physics"].get("propellant_kg", 0.0))
            samples = [_sample_from_env(obs, info, action=None)]
            max_steps = round(env_kwargs["max_seconds"] / 0.02) + 10
            peak_g = 0.0
            max_tilt_deg = math.degrees(tilt_angle_rad(obs[6:10]))
            outcome = "timeout"

            for _ in range(max_steps):
                if ctrl is not None:
                    action = ctrl(obs, info=info)
                else:
                    action = env.action_space.sample()
                obs, _, terminated, truncated, info = env.step(action)
                samples.append(_sample_from_env(obs, info, action=action))

                phys = info["physics"]
                if "g_load" in phys and phys["g_load"] is not None:
                    g_now = abs(float(phys["g_load"]))
                else:
                    mass = max(1.0, float(phys.get("mass_kg", 2500.0)))
                    g_now = float(phys.get("thrust_n", 0.0)) / (mass * 9.80665)
                peak_g = max(peak_g, g_now)
                max_tilt_deg = max(
                    max_tilt_deg, math.degrees(tilt_angle_rad(obs[6:10]))
                )

                if terminated or truncated:
                    outcome = str(
                        info.get("outcome") or ("timeout" if truncated else "crashed")
                    )
                    break

            recording = build_recording_v2(
                samples=samples,
                vehicle=vehicle,
                environment=environment,
            )
            final_phys = info["physics"]
            pad_pos = final_phys.get("pad_pos_m", [0.0, 0.0, 0.0])
            pad_vel = final_phys.get("pad_vel_mps", [0.0, 0.0, 0.0])
            err_xy = math.hypot(
                float(obs[0]) - float(pad_pos[0]), float(obs[1]) - float(pad_pos[1])
            )
            rel_vx = float(obs[3]) - float(pad_vel[0])
            rel_vy = float(obs[4]) - float(pad_vel[1])
            rel_vz = float(obs[5]) - float(pad_vel[2])
            td_speed = math.sqrt(rel_vx * rel_vx + rel_vy * rel_vy + rel_vz * rel_vz)
            final_prop_kg = float(final_phys.get("propellant_kg", 0.0))
            fuel_used_kg = max(0.0, init_prop_kg - final_prop_kg)
            td_tilt_deg = math.degrees(tilt_angle_rad(obs[6:10]))

            # Composite 0-100 mission score for Fleet Arena leaderboard
            if outcome == "landed":
                prec_pts = 25.0 * math.exp(-err_xy / 3.0)
                soft_pts = 15.0 * math.exp(-td_speed / 1.5)
                fuel_pts = 15.0 * max(0.0, 1.0 - fuel_used_kg / max(1.0, init_prop_kg))
                g_pen = max(0.0, (peak_g - 3.0) * 3.0)
                score = float(
                    np.clip(45.0 + prec_pts + soft_pts + fuel_pts - g_pen, 0.0, 100.0)
                )
            else:
                score = float(np.clip(15.0 * math.exp(-err_xy / 10.0), 0.0, 20.0))

            metrics = {
                "policy": policy_name,
                "outcome": outcome,
                "landing_error_m": round(err_xy, 3),
                "fuel_used_kg": round(fuel_used_kg, 2),
                "fuel_remaining_kg": round(final_prop_kg, 2),
                "touchdown_speed_mps": round(td_speed, 3),
                "touchdown_vz_mps": round(abs(rel_vz), 3),
                "touchdown_tilt_deg": round(td_tilt_deg, 2),
                "max_tilt_deg": round(max_tilt_deg, 2),
                "peak_g": round(peak_g, 3),
                "duration_s": round(float(info.get("time", 0.0)), 3),
                "score": round(score, 2),
            }
            return recording, metrics
        finally:
            env.close()

    def rollout(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Run a full episode and return a validated Telemetry v2 recording JSON."""
        env_kwargs, reset_opts = _parse_reset_payload(payload)
        policy_name = str(payload.get("policy", "autopilot")).lower()
        if policy_name not in SUPPORTED_POLICIES:
            raise ValueError(f"policy must be one of {SUPPORTED_POLICIES}")
        seed = payload.get("seed")
        seed_int = None if seed is None else int(_finite_float(seed, "seed"))
        ckpt_path = payload.get("checkpoint_path")
        recording, _ = self._run_single_policy_episode(
            env_kwargs=env_kwargs,
            reset_opts=reset_opts,
            policy_name=policy_name,
            seed_int=seed_int,
            ckpt_path=ckpt_path,
        )
        prop_type = str(payload.get("propellant_type", "kerolox")).lower()
        recording["vehicle"].setdefault("propellant_type", prop_type)
        if "use_ekf" in payload:
            recording["environment"].setdefault("use_ekf", bool(payload["use_ekf"]))
        return recording

    def arena_compare(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Run multiple policies on the exact same seed/scenario and return synchronized trajectories."""
        env_kwargs, reset_opts = _parse_reset_payload(payload)
        raw_policies = payload.get("policies", ["rl", "gfold", "autopilot"])
        if not isinstance(raw_policies, list) or not raw_policies:
            raise ValueError("policies must be a non-empty list of policy names")
        policies: list[str] = []
        for item in raw_policies:
            p = str(item).lower()
            if p not in SUPPORTED_POLICIES or p == "manual":
                raise ValueError(
                    "arena policy must be one of ('rl', 'rl_ppo', 'rl_sac', 'rl_td3', 'gfold', 'mpc', 'autopilot', 'random'), "
                    f"got {p!r}"
                )
            if p not in policies:
                policies.append(p)

        seed = payload.get("seed", 42)
        seed_int = int(_finite_float(seed, "seed"))
        ckpt_path = payload.get("checkpoint_path")

        runs: dict[str, Any] = {}
        scorecard: list[dict[str, Any]] = []
        for p_name in policies:
            rec, metrics = self._run_single_policy_episode(
                env_kwargs=env_kwargs,
                reset_opts=reset_opts,
                policy_name=p_name,
                seed_int=seed_int,
                ckpt_path=ckpt_path,
            )
            runs[p_name] = {"recording": rec, "metrics": metrics}
            scorecard.append(metrics)

        scorecard_sorted = sorted(
            scorecard,
            key=lambda m: (m["outcome"] == "landed", m["score"], -m["landing_error_m"]),
            reverse=True,
        )
        winner = scorecard_sorted[0]["policy"] if scorecard_sorted else None
        return {
            "seed": seed_int,
            "scenario": str(payload.get("scenario", "windy")),
            "planet": env_kwargs["planet"],
            "material_preset": env_kwargs["material_preset"],
            "winner": winner,
            "scorecard": scorecard_sorted,
            "runs": runs,
        }

    def evaluate(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Run multi-seed evaluation benchmark comparing autopilot vs RL checkpoint."""
        num_seeds = int(
            _finite_float(payload.get("num_seeds", 12), "num_seeds", lo=1, hi=50)
        )
        raw_seeds = payload.get("seeds")
        if raw_seeds is not None:
            if not isinstance(raw_seeds, list) or not raw_seeds:
                raise ValueError("seeds must be a non-empty list of integers")
            seeds = [int(_finite_float(s, "seed")) for s in raw_seeds]
        else:
            seeds = list(range(1000, 1000 + num_seeds))

        planet = str(payload.get("planet", "earth"))
        material_preset = str(payload.get("material_preset", "al_li_2195"))
        wind_speed = _finite_float(
            payload.get("wind_speed_mps", 4.5), "wind_speed_mps", lo=0.0, hi=50.0
        )
        turbulence = _finite_float(
            payload.get("turbulence", 0.25), "turbulence", lo=0.0, hi=15.0
        )
        ckpt_path = payload.get("checkpoint_path")
        include_random = bool(payload.get("include_random", False))

        def _make_env() -> gym.Env:
            return gym.make(
                REALISTIC_ENV_ID,
                planet=planet,
                material_preset=material_preset,
                max_seconds=40.0,
            )

        ap_holder: list[RealisticAutopilot] = [RealisticAutopilot()]

        def _ap_reset(env: Any) -> None:
            ap = RealisticAutopilot.from_env(env)
            ap.reset()
            ap_holder[0] = ap

        results: dict[str, Any] = {
            "planet": planet,
            "material_preset": material_preset,
            "wind_speed_mps": wind_speed,
            "turbulence": turbulence,
            "seeds": seeds,
            "policies": {},
        }
        results["policies"]["autopilot"] = evaluate_policy_on_env(
            _make_env,
            lambda obs, info: ap_holder[0](obs, info=info),
            policy_reset=_ap_reset,
            seeds=seeds,
            wind_speed_mps=wind_speed,
            turbulence=turbulence,
            planet=planet,
            material_preset=material_preset,
        )

        rl_policy = self._resolve_rl_policy(ckpt_path)
        if rl_policy is not None:
            results["policies"]["rl"] = evaluate_policy_on_env(
                _make_env,
                rl_policy,
                policy_reset=rl_policy.reset,
                seeds=seeds,
                wind_speed_mps=wind_speed,
                turbulence=turbulence,
                planet=planet,
                material_preset=material_preset,
            )
            results["checkpoint_path"] = str(rl_policy.run_dir)
        else:
            results["checkpoint_path"] = None

        if include_random:
            results["policies"]["random"] = evaluate_policy_on_env(
                _make_env,
                None,
                seeds=seeds,
                wind_speed_mps=wind_speed,
                turbulence=turbulence,
                planet=planet,
                material_preset=material_preset,
            )
        return results

    def close_all(self) -> None:
        with self._lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
        for sess in sessions:
            with sess.lock:
                sess.env.close()


@dataclass
class _TrainJob:
    job_id: str
    total_timesteps: int
    status: str = "running"
    timesteps: int = 0
    mean_reward: float = 0.0
    landing_rate: float = 0.0
    history: list[dict[str, Any]] = field(default_factory=list)
    checkpoint_path: str | None = None
    error: str | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    started_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "status": self.status,
            "timesteps": self.timesteps,
            "total_timesteps": self.total_timesteps,
            "mean_reward": self.mean_reward,
            "landing_rate": self.landing_rate,
            "history": list(self.history),
            "checkpoint_path": self.checkpoint_path,
            "error": self.error,
        }


class TrainingJobManager:
    """Thread-safe background RL training job runner."""

    def __init__(self, *, runs_dir: Path | None = None) -> None:
        self.runs_dir = runs_dir or (_repo_root() / "runs" / "realistic")
        self._jobs: dict[str, _TrainJob] = {}
        self._lock = threading.Lock()

    def start_job(self, payload: dict[str, Any]) -> dict[str, Any]:
        preset = payload.get("preset")
        if preset is not None and not isinstance(preset, dict):
            raise ValueError("preset must be a JSON object")
        algorithm = str(payload.get("algorithm", "ppo")).lower()
        total_timesteps = int(
            _finite_float(
                payload.get("total_timesteps", 10_000),
                "total_timesteps",
                lo=64,
                hi=2_000_000,
            )
        )
        seed = int(_finite_float(payload.get("seed", 42), "seed"))
        cfg = RealisticTrainConfig.from_preset(
            preset,
            algorithm=algorithm,
            total_timesteps=total_timesteps,
            seed=seed,
        )

        job_id = uuid4().hex[:12]
        job = _TrainJob(job_id=job_id, total_timesteps=cfg.total_timesteps)
        with self._lock:
            self._jobs[job_id] = job

        def _on_progress(snap: dict[str, Any]) -> None:
            with self._lock:
                job.timesteps = int(snap["step"])
                job.mean_reward = float(snap["reward"])
                job.landing_rate = float(snap["landing_rate"])
                job.history.append(
                    {
                        "step": job.timesteps,
                        "reward": job.mean_reward,
                        "landing_rate": job.landing_rate,
                    }
                )

        def _runner() -> None:
            try:
                run_dir = train_realistic(
                    cfg,
                    output=self.runs_dir,
                    on_progress=_on_progress,
                    cancel_event=job.cancel_event,
                )
                with self._lock:
                    job.checkpoint_path = str(run_dir)
                    job.timesteps = max(job.timesteps, cfg.total_timesteps)
                    job.status = (
                        "cancelled" if job.cancel_event.is_set() else "completed"
                    )
            except (ValueError, TypeError, RuntimeError, OSError) as exc:
                with self._lock:
                    job.status = "failed"
                    job.error = str(exc)

        thread = threading.Thread(
            target=_runner, name=f"apogee-train-{job_id}", daemon=True
        )
        thread.start()
        return {"job_id": job_id, "status": "running"}

    def get_status(self, job_id: str | None) -> dict[str, Any]:
        with self._lock:
            if not job_id:
                return {"jobs": [j.to_dict() for j in self._jobs.values()]}
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(f"unknown job_id: {job_id}")
            return job.to_dict()

    def cancel_all(self) -> None:
        with self._lock:
            for job in self._jobs.values():
                job.cancel_event.set()


class ApogeeStudioServer(ThreadingHTTPServer):
    """Multi-threaded HTTP server owning session & training managers and static roots."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        *,
        repo_root: Path | None = None,
        runs_dir: Path | None = None,
    ) -> None:
        self.repo_root = Path(repo_root) if repo_root is not None else _repo_root()
        self.runs_dir = (
            Path(runs_dir)
            if runs_dir is not None
            else (self.repo_root / "runs" / "realistic")
        )
        self.app_roots: dict[str, Path] = {
            "apogee": self.repo_root / "apps" / "apogee" / "dist",
            "launch-tower": self.repo_root / "apps" / "launch-tower" / "dist",
            "policy-xray": self.repo_root / "apps" / "policy-xray" / "dist",
            "vehicle-lab": self.repo_root / "apps" / "vehicle-lab" / "dist",
            "flight-forensics": self.repo_root / "apps" / "flight-forensics" / "dist",
            "fleet-arena": self.repo_root / "apps" / "fleet-arena" / "dist",
            "mission-planner": self.repo_root / "apps" / "mission-planner" / "dist",
            "wind-tunnel": self.repo_root / "apps" / "wind-tunnel" / "dist",
            "rl-lab": self.repo_root / "apps" / "rl-lab" / "dist",
            "viewer": self.repo_root / "apps" / "viewer" / "dist",
        }
        self._shutdown_event = threading.Event()
        self.sessions = SimSessionManager(
            runs_dir=self.runs_dir, repo_root=self.repo_root
        )
        self.trainer = TrainingJobManager(runs_dir=self.runs_dir)
        super().__init__(server_address, ApogeeRequestHandler)

    def server_close(self) -> None:
        self._shutdown_event.set()
        self.trainer.cancel_all()
        self.sessions.close_all()
        super().server_close()


class ApogeeRequestHandler(BaseHTTPRequestHandler):
    """HTTP handler for APOGEE multi-app static files and simulation/RL JSON APIs."""

    server: ApogeeStudioServer

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_cors(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _send_json(self, status: int, data: Any) -> None:
        body = json.dumps(data, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self._send_cors()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, status: int, html: str) -> None:
        body = html.encode("utf-8")
        self.send_response(status)
        self._send_cors()
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValueError("invalid Content-Length") from exc
        if length < 0 or length > MAX_REQUEST_BYTES:
            raise ValueError("request body too large")
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid JSON payload: {exc}") from exc
        if not isinstance(parsed, dict):
            raise TypeError("JSON body must be an object")
        return parsed

    def _serve_static_from(self, root: Path, rel_path: str, app_name: str) -> None:
        root_resolved = root.resolve()
        if not root_resolved.exists():
            self._send_html(
                HTTPStatus.OK,
                (
                    "<!doctype html><html><body style='font-family:monospace;background:#0b0f17;color:#e2e8f0;padding:2rem'>"
                    f"<h2>APOGEE — {app_name}</h2>"
                    f"<p>Static build not found at <code>{root}</code>. Run the app build script or use the live API at <code>/api/health</code>.</p>"
                    "<ul>"
                    "<li><a style='color:#38bdf8' href='/apogee/'>APOGEE Simulator (/apogee/)</a></li>"
                    "<li><a style='color:#38bdf8' href='/launch-tower/'>Tower &amp; Launch (/launch-tower/)</a></li>"
                    "<li><a style='color:#38bdf8' href='/policy-xray/'>Policy X-Ray (/policy-xray/)</a></li>"
                    "<li><a style='color:#38bdf8' href='/vehicle-lab/'>Vehicle Lab CAD (/vehicle-lab/)</a></li>"
                    "<li><a style='color:#38bdf8' href='/flight-forensics/'>Flight Forensics (/flight-forensics/)</a></li>"
                    "<li><a style='color:#38bdf8' href='/fleet-arena/'>Fleet Arena (/fleet-arena/)</a></li>"
                    "<li><a style='color:#38bdf8' href='/mission-planner/'>Mission Planner (/mission-planner/)</a></li>"
                    "<li><a style='color:#38bdf8' href='/wind-tunnel/'>Wind Tunnel Lab (/wind-tunnel/)</a></li>"
                    "<li><a style='color:#38bdf8' href='/rl-lab/'>RL Training Lab (/rl-lab/)</a></li>"
                    "<li><a style='color:#38bdf8' href='/viewer/'>Flight Replay (/viewer/)</a></li>"
                    "</ul></body></html>"
                ),
            )
            return

        clean = rel_path.lstrip("/") or "index.html"
        target = (root_resolved / clean).resolve()
        if not target.is_relative_to(root_resolved):
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "forbidden path"})
            return
        if target.is_dir():
            target = (target / "index.html").resolve()
        if not target.exists() or not target.is_file():
            self._send_json(
                HTTPStatus.NOT_FOUND, {"error": f"asset not found: {clean}"}
            )
            return

        ctype, _ = mimetypes.guess_type(str(target))
        if target.suffix == ".js":
            ctype = "application/javascript; charset=utf-8"
        elif target.suffix == ".css":
            ctype = "text/css; charset=utf-8"
        elif target.suffix == ".json":
            ctype = "application/json; charset=utf-8"
        elif not ctype:
            ctype = "application/octet-stream"

        data = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        self._send_cors()
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self._send_cors()
        self.end_headers()

    def _handle_sse_stream(self, qs: dict[str, list[str]]) -> None:
        """Stream live simulation frames over Server-Sent Events (`text/event-stream`)."""
        session_id = (qs.get("session_id", [""])[0] or "").strip()
        if not session_id:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "session_id is required"})
            return
        if not self.server.sessions.has_session(session_id):
            self._send_json(
                HTTPStatus.NOT_FOUND, {"error": f"unknown session_id: {session_id}"}
            )
            return

        try:
            hz = _finite_float(float(qs.get("hz", ["20"])[0]), "hz", lo=1.0, hi=60.0)
            max_frames = int(
                _finite_float(
                    float(qs.get("max_frames", ["600"])[0]),
                    "max_frames",
                    lo=1.0,
                    hi=float(MAX_SSE_FRAMES),
                )
            )
            steps_per_frame = int(
                _finite_float(
                    float(qs.get("steps_per_frame", ["1"])[0]),
                    "steps_per_frame",
                    lo=1.0,
                    hi=10.0,
                )
            )
        except (ValueError, TypeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        policy_override = qs.get("policy", [None])[0]
        if policy_override is not None:
            pol_str = str(policy_override).lower()
            if pol_str not in SUPPORTED_POLICIES:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": f"policy must be one of {SUPPORTED_POLICIES}"},
                )
                return
        else:
            pol_str = None

        self.send_response(HTTPStatus.OK)
        self._send_cors()
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        self.close_connection = True

        period_s = 1.0 / hz
        frames_sent = 0
        try:
            for frame_idx in range(1, max_frames + 1):
                if self.server._shutdown_event.is_set():
                    break
                t_start = time.perf_counter()
                step_payload: dict[str, Any] = {
                    "session_id": session_id,
                    "steps": steps_per_frame,
                }
                if pol_str is not None:
                    step_payload["policy"] = pol_str
                try:
                    res = self.server.sessions.step_session(step_payload)
                except (KeyError, ValueError) as exc:
                    err_chunk = (
                        f"event: error\ndata: {json.dumps({'error': str(exc)})}\n\n"
                    ).encode()
                    self.wfile.write(err_chunk)
                    self.wfile.flush()
                    break

                samples = res.get("samples", [])
                done = bool(res.get("done", False))
                outcome = res.get("outcome")
                if samples:
                    frames_sent += 1
                    frame_data = {
                        "session_id": session_id,
                        "frame": frame_idx,
                        "sample": samples[-1],
                        "samples": samples,
                        "done": done,
                        "outcome": outcome,
                    }
                    chunk = (
                        "event: frame\n"
                        f"data: {json.dumps(frame_data, allow_nan=False)}\n\n"
                    ).encode()
                    self.wfile.write(chunk)
                    self.wfile.flush()

                if done:
                    done_data = {
                        "session_id": session_id,
                        "outcome": outcome,
                        "frames": frames_sent,
                    }
                    done_chunk = (
                        "event: done\n"
                        f"data: {json.dumps(done_data, allow_nan=False)}\n\n"
                    ).encode()
                    self.wfile.write(done_chunk)
                    self.wfile.flush()
                    break

                remaining = period_s - (time.perf_counter() - t_start)
                if remaining > 0.0 and self.server._shutdown_event.wait(
                    timeout=remaining
                ):
                    break
        except (
            BrokenPipeError,
            ConnectionResetError,
            ConnectionAbortedError,
            OSError,
        ):
            # Client disconnected cleanly — exit handler thread immediately.
            return

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/health":
            self._send_json(HTTPStatus.OK, {"ok": True, "version": SERVER_VERSION})
            return

        if path == "/api/presets":
            cfg = load_realistic_config()
            self._send_json(
                HTTPStatus.OK,
                {
                    "planets": list_planet_presets(),
                    "materials": list_hull_presets(),
                    "propellants": list_propellant_specs(),
                    "engine_clusters": list_engine_cluster_presets(),
                    "vehicle_presets": list_vehicle_presets(),
                    "policies": list(SUPPORTED_POLICIES),
                    "sensor_faults": list(SUPPORTED_SENSOR_FAULTS),
                    "scenarios": list_scenarios(),
                    "zoo_checkpoints": list_zoo_checkpoints(self.server.repo_root),
                    "checkpoints": list_realistic_checkpoints(
                        self.server.runs_dir,
                        include_bundled=True,
                        repo_root=self.server.repo_root,
                    ),
                    "defaults": cfg.get("environment_defaults", {}),
                },
            )
            return

        if path == "/api/scenarios":
            self._send_json(HTTPStatus.OK, {"scenarios": list_scenarios()})
            return

        if path == "/api/zoo/benchmark":
            self._send_json(HTTPStatus.OK, load_zoo_benchmark(self.server.repo_root))
            return

        if path == "/api/sim/stream":
            self._handle_sse_stream(parse_qs(parsed.query))
            return

        if path == "/api/train/status":
            qs = parse_qs(parsed.query)
            job_id = qs.get("job_id", [None])[0]
            try:
                status = self.server.trainer.get_status(job_id)
                self._send_json(HTTPStatus.OK, status)
            except KeyError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            return

        if path.startswith("/api/"):
            self._send_json(
                HTTPStatus.NOT_FOUND, {"error": f"unknown endpoint: {path}"}
            )
            return

        # Static multi-app routes:
        if path in ("", "/"):
            apogee_dist = self.server.app_roots["apogee"]
            if apogee_dist.exists():
                self.send_response(HTTPStatus.FOUND)
                self._send_cors()
                self.send_header("Location", "/apogee/")
                self.end_headers()
                return
            viewer_dist = self.server.app_roots["viewer"]
            if viewer_dist.exists():
                self._serve_static_from(viewer_dist, "index.html", "viewer")
                return
            self._serve_static_from(apogee_dist, "index.html", "apogee")
            return

        for app_name, dist_dir in self.server.app_roots.items():
            prefix = f"/{app_name}"
            if path == prefix:
                self.send_response(HTTPStatus.FOUND)
                self._send_cors()
                self.send_header("Location", f"{prefix}/")
                self.end_headers()
                return
            if path.startswith(f"{prefix}/"):
                rel = path[len(prefix) + 1 :]
                self._serve_static_from(dist_dir, rel, app_name)
                return

        # Fallback: check viewer dist for root-relative assets when opened directly.
        self._serve_static_from(self.server.app_roots["viewer"], path, "viewer")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        try:
            payload = self._read_json_body()
        except (ValueError, TypeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        try:
            if path == "/api/sim/reset":
                result = self.server.sessions.create_session(payload)
                self._send_json(HTTPStatus.OK, result)
            elif path == "/api/sim/step":
                result = self.server.sessions.step_session(payload)
                self._send_json(HTTPStatus.OK, result)
            elif path == "/api/sim/fault":
                result = self.server.sessions.inject_fault(payload)
                self._send_json(HTTPStatus.OK, result)
            elif path == "/api/sim/sensor_fault":
                result = self.server.sessions.inject_sensor_fault(payload)
                self._send_json(HTTPStatus.OK, result)
            elif path == "/api/sim/rollout":
                result = self.server.sessions.rollout(payload)
                self._send_json(HTTPStatus.OK, result)
            elif path == "/api/sim/evaluate":
                result = self.server.sessions.evaluate(payload)
                self._send_json(HTTPStatus.OK, result)
            elif path == "/api/xray/inspect":
                result = self.server.sessions.inspect_xray(payload)
                self._send_json(HTTPStatus.OK, result)
            elif path == "/api/staging/run":
                result = run_staging_mission_request(payload)
                self._send_json(HTTPStatus.OK, result)
            elif path == "/api/tower/catch":
                result = run_tower_catch_request(payload)
                self._send_json(HTTPStatus.OK, result)
            elif path == "/api/dual/run":
                result = run_dual_booster_request(payload)
                self._send_json(HTTPStatus.OK, result)
            elif path == "/api/guidance/trajectory":
                result = compute_guidance_trajectory(payload)
                self._send_json(HTTPStatus.OK, result)
            elif path == "/api/arena/compare":
                result = self.server.sessions.arena_compare(payload)
                self._send_json(HTTPStatus.OK, result)
            elif path == "/api/vehicle/design":
                result = compute_vehicle_design(payload)
                self._send_json(HTTPStatus.OK, result)
            elif path == "/api/forensics/analyze":
                include_csv = bool(payload.get("include_csv", False))
                if "session_id" in payload and "samples" not in payload:
                    rec = self.server.sessions.get_session_recording(
                        str(payload["session_id"])
                    )
                elif isinstance(payload.get("recording"), dict):
                    rec = payload["recording"]
                else:
                    rec = payload
                result = compute_flight_forensics(rec, include_csv=include_csv)
                self._send_json(HTTPStatus.OK, result)
            elif path == "/api/montecarlo/run":
                result = self.server.sessions.run_monte_carlo_request(payload)
                self._send_json(HTTPStatus.OK, result)
            elif path == "/api/train/start":
                result = self.server.trainer.start_job(payload)
                self._send_json(HTTPStatus.ACCEPTED, result)
            elif path == "/api/wind-tunnel/analyze":
                result = compute_wind_tunnel_analysis(payload)
                self._send_json(HTTPStatus.OK, result)
            else:
                self._send_json(
                    HTTPStatus.NOT_FOUND, {"error": f"unknown endpoint: {path}"}
                )
        except KeyError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
        except (ValueError, TypeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except (RuntimeError, OSError) as exc:
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": f"internal server error: {exc}"},
            )


def create_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    *,
    repo_root: Path | None = None,
    runs_dir: Path | None = None,
) -> ApogeeStudioServer:
    """Create (without starting serve_forever) an APOGEE Studio HTTP server."""
    return ApogeeStudioServer((host, int(port)), repo_root=repo_root, runs_dir=runs_dir)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run the APOGEE Live Simulation & RL Studio server."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--runs-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    server = create_server(host=args.host, port=args.port, runs_dir=args.runs_dir)
    actual_host, actual_port = server.server_address[:2]
    print(
        f"APOGEE Studio Server v{SERVER_VERSION} listening on http://{actual_host}:{actual_port}"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
