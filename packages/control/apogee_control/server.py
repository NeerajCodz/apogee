"""Thread-safe HTTP backend server for APOGEE Live Simulation, Wind Tunnel & RL Studio.

Serves:
- Multi-app static UIs (`/`, `/apogee/`, `/wind-tunnel/`, `/rl-lab/`, `/viewer/`)
- `GET  /api/health`
- `GET  /api/presets`
- `POST /api/sim/reset`
- `POST /api/sim/step`
- `POST /api/sim/rollout`
- `POST /api/sim/evaluate`
- `POST /api/train/start`
- `GET  /api/train/status?job_id=...`
- `POST /api/wind-tunnel/analyze`

Uses only Python 3.12 stdlib (`http.server`, `threading`, `json`, `mimetypes`, `urllib.parse`)
plus APOGEE's existing project packages.
"""

from __future__ import annotations

import argparse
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
from apogee_material import build_vehicle_spec, list_hull_presets
from apogee_physics import compute_mass_properties

import apogee.envs  # noqa: F401 - ensure Apogee/RealisticRocketLanding-v1 is registered
from apogee.telemetry.v2 import build_recording_v2, build_sample_v2
from apogee_control.realistic_controller import (
    ACTION_DIM,
    RealisticAutopilot,
    load_realistic_config,
)
from apogee_control.realistic_train import (
    REALISTIC_ENV_ID,
    RealisticPolicy,
    RealisticTrainConfig,
    evaluate_policy_on_env,
    list_realistic_checkpoints,
    load_realistic_policy,
    train_realistic,
)

SERVER_VERSION = "2.0"
MAX_REQUEST_BYTES = 1_048_576
MAX_SESSIONS = 16
MAX_STEP_BATCH = 250
SUPPORTED_POLICIES = ("autopilot", "rl", "manual", "random")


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
    defaults = load_realistic_config().get("environment_defaults", {})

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

    if "scenario" in payload and payload["scenario"] is not None:
        reset_opts["scenario"] = str(payload["scenario"])

    env_kwargs: dict[str, Any] = {
        "planet": planet,
        "gravity_mps2": gravity_val,
        "material_preset": material_preset,
        "propellant_fraction": prop_frac,
        "mean_wind_mps": tuple(mean_wind),
        "turbulence_intensity": turbulence,
        "max_seconds": max_seconds,
    }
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


@dataclass
class _SimSession:
    session_id: str
    env: gym.Env
    autopilot: RealisticAutopilot
    policy_name: str
    rl_policy: RealisticPolicy | None
    last_obs: np.ndarray
    last_info: dict[str, Any]
    done: bool = False
    outcome: str | None = None
    vehicle: dict[str, Any] = field(default_factory=dict)
    environment: dict[str, Any] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)


class SimSessionManager:
    """Thread-safe bounded LRU manager for active live MuJoCo simulation sessions."""

    def __init__(
        self, *, max_sessions: int = MAX_SESSIONS, runs_dir: Path | None = None
    ) -> None:
        self.max_sessions = max(1, int(max_sessions))
        self.runs_dir = runs_dir or (_repo_root() / "runs" / "realistic")
        self._sessions: OrderedDict[str, _SimSession] = OrderedDict()
        self._lock = threading.Lock()
        self._policy_cache: dict[str, RealisticPolicy] = {}

    def _resolve_rl_policy(self, checkpoint_path: str | None) -> RealisticPolicy | None:
        if checkpoint_path:
            key = str(Path(checkpoint_path).resolve())
        else:
            ckpts = list_realistic_checkpoints(self.runs_dir)
            if not ckpts:
                return None
            key = str(Path(ckpts[0]["path"]).resolve())
        if key not in self._policy_cache:
            self._policy_cache[key] = load_realistic_policy(key)
        return self._policy_cache[key]

    def create_session(self, payload: dict[str, Any]) -> dict[str, Any]:
        env_kwargs, reset_opts = _parse_reset_payload(payload)
        policy_name = str(payload.get("policy", "autopilot")).lower()
        if policy_name not in SUPPORTED_POLICIES:
            raise ValueError(f"policy must be one of {SUPPORTED_POLICIES}")
        seed = payload.get("seed")
        seed_int = None if seed is None else int(_finite_float(seed, "seed"))
        ckpt_path = payload.get("checkpoint_path")

        rl_policy = None
        if policy_name == "rl":
            rl_policy = self._resolve_rl_policy(ckpt_path)
            if rl_policy is None:
                raise ValueError(
                    "no trained RL checkpoint available; train one or provide checkpoint_path"
                )

        env = gym.make(REALISTIC_ENV_ID, **env_kwargs)
        try:
            obs, info = env.reset(seed=seed_int, options=reset_opts)
            autopilot = RealisticAutopilot.from_env(env)
            autopilot.reset()
            if rl_policy is not None:
                rl_policy.reset(env)
            session_id = uuid4().hex[:12]
            session = _SimSession(
                session_id=session_id,
                env=env,
                autopilot=autopilot,
                policy_name=policy_name,
                rl_policy=rl_policy,
                last_obs=obs,
                last_info=info,
                vehicle=dict(info["vehicle"]),
                environment=dict(info["environment"]),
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
            "sample": _sample_from_env(obs, info, action=None),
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
            if policy_name == "rl" and (ckpt_path or session.rl_policy is None):
                rl_policy = self._resolve_rl_policy(ckpt_path)
                if rl_policy is None:
                    raise ValueError("no trained RL checkpoint available")
                rl_policy.reset(session.env)
                session.rl_policy = rl_policy

            samples: list[dict[str, Any]] = []
            for _ in range(steps_raw):
                if session.done:
                    break
                if policy_name == "autopilot":
                    action = session.autopilot(session.last_obs, info=session.last_info)
                elif policy_name == "rl" and session.rl_policy is not None:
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
                samples.append(_sample_from_env(obs, info, action=action))

            return {
                "samples": samples,
                "done": session.done,
                "outcome": session.outcome,
            }

    def rollout(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Run a full episode and return a validated Telemetry v2 recording JSON."""
        env_kwargs, reset_opts = _parse_reset_payload(payload)
        policy_name = str(payload.get("policy", "autopilot")).lower()
        if policy_name not in SUPPORTED_POLICIES:
            raise ValueError(f"policy must be one of {SUPPORTED_POLICIES}")
        seed = payload.get("seed")
        seed_int = None if seed is None else int(_finite_float(seed, "seed"))
        ckpt_path = payload.get("checkpoint_path")

        rl_policy = None
        if policy_name == "rl":
            rl_policy = self._resolve_rl_policy(ckpt_path)
            if rl_policy is None:
                raise ValueError("no trained RL checkpoint available")

        env = gym.make(REALISTIC_ENV_ID, **env_kwargs)
        try:
            obs, info = env.reset(seed=seed_int, options=reset_opts)
            vehicle = dict(info["vehicle"])
            environment = dict(info["environment"])
            autopilot = RealisticAutopilot.from_env(env)
            autopilot.reset()
            if rl_policy is not None:
                rl_policy.reset(env)

            samples = [_sample_from_env(obs, info, action=None)]
            max_steps = round(env_kwargs["max_seconds"] / 0.02) + 10
            for _ in range(max_steps):
                if policy_name == "autopilot":
                    action = autopilot(obs, info=info)
                elif policy_name == "rl" and rl_policy is not None:
                    action = rl_policy(obs, info=info)
                else:
                    action = env.action_space.sample()
                obs, _, terminated, truncated, info = env.step(action)
                samples.append(_sample_from_env(obs, info, action=action))
                if terminated or truncated:
                    break
            return build_recording_v2(
                samples=samples,
                vehicle=vehicle,
                environment=environment,
            )
        finally:
            env.close()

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

        rl_policy = (
            self._resolve_rl_policy(ckpt_path)
            if (ckpt_path or list_realistic_checkpoints(self.runs_dir))
            else None
        )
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
            "wind-tunnel": self.repo_root / "apps" / "wind-tunnel" / "dist",
            "rl-lab": self.repo_root / "apps" / "rl-lab" / "dist",
            "viewer": self.repo_root / "apps" / "viewer" / "dist",
        }
        self.sessions = SimSessionManager(runs_dir=self.runs_dir)
        self.trainer = TrainingJobManager(runs_dir=self.runs_dir)
        super().__init__(server_address, ApogeeRequestHandler)

    def server_close(self) -> None:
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
                    "policies": list(SUPPORTED_POLICIES),
                    "checkpoints": list_realistic_checkpoints(self.server.runs_dir),
                    "defaults": cfg.get("environment_defaults", {}),
                },
            )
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
            elif path == "/api/sim/rollout":
                result = self.server.sessions.rollout(payload)
                self._send_json(HTTPStatus.OK, result)
            elif path == "/api/sim/evaluate":
                result = self.server.sessions.evaluate(payload)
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
