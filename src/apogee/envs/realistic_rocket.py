"""Realistic 3D MuJoCo rocket landing environment (`Apogee/RealisticRocketLanding-v1`)."""

from __future__ import annotations

import math
from collections import deque
from importlib.resources import files
from typing import Any, ClassVar

import gymnasium as gym
import mujoco
import numpy as np
from apogee_aerodynamics import AerodynamicsModel, AtmosphereModel, WindModel
from apogee_material import VehicleSpec, build_vehicle_spec, get_engine_cluster_preset
from apogee_navigation import (
    EKFConfig,
    EKFState,
    NavigationEKF,
    SensorConfig,
    SensorSuite,
)
from apogee_physics import (
    DroneshipMotionModel,
    DroneshipPose,
    GravityModel,
    MassProperties,
    PropellantSloshModel,
    PropulsionModel,
    ThermalAndLoadModel,
    compute_mass_properties,
    sync_mujoco_mass_properties,
)
from gymnasium import spaces

_FOOT_GEOM_NAMES = ("foot_x_pos", "foot_x_neg", "foot_y_pos", "foot_y_neg")
_FOOT_RADIUS_M = 0.15
_PAD_RADIUS_M = 14.5
_PAD_MODES = ("fixed", "droneship")
_ALLOWED_OPTIONS = {
    "planet",
    "gravity_mps2",
    "material_preset",
    "propellant_fraction",
    "mean_wind_mps",
    "turbulence_intensity",
    "position",
    "velocity",
    "attitude",
    "scenario",
    "engine_cluster",
    "engine_out_time_s",
    "engine_out_index",
    "pad_mode",
    "droneship_sea_state",
    "sensor_noise",
    "sensor_latency_steps",
    "enable_slosh",
    "use_ekf",
}
_SCENARIOS = (
    "train",
    "evaluation",
    "debug",
    "windy",
    "hover_slam",
    "droneship",
    "engine_out",
    "reentry_burn",
    "sensor_noisy",
)


def _finite_array(value: Any, name: str) -> np.ndarray:
    try:
        arr = np.asarray(value)
        if arr.dtype.kind not in "iuf":
            raise ValueError
        arr = arr.astype(np.float64, copy=False)
        if not np.isfinite(arr).all():
            raise ValueError
        return arr
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain finite real numbers") from exc


def _interval(
    value: Any, name: str, minimum: Any, maximum: Any
) -> tuple[np.ndarray, np.ndarray]:
    data = _finite_array(value, name)
    if data.shape == (3,):
        low = high = data
    elif data.shape == (2, 3):
        low, high = data
    else:
        raise ValueError(f"{name} must have shape (3,) or (2, 3)")
    if np.any(low < minimum) or np.any(high > maximum) or np.any(low > high):
        raise ValueError(f"invalid {name} range")
    return low, high


class RealisticRocketLandingEnv(gym.Env):
    """Realistic 3D booster landing environment with live mass/CoM/inertia, slosh, clusters, thermal, wind, and droneship.

    Action space (`Box(-1, 1, (4,), float32)`):
      - `action[0]`: throttle command (`<= -0.96` -> MECO cutoff, else `[min_throttle, 1.0]`)
      - `action[1]`: TVC pitch gimbal command (`+` -> `+tau_y` around body +Y, tilts nose toward +X)
      - `action[2]`: TVC yaw gimbal command (`+` -> `+tau_x` around body +X, tilts nose toward -Y)
      - `action[3]`: cold-gas RCS roll command (`+` -> `+tau_z` around body +Z)

    Observation space (`Box((22,), float32)`):
      `[pos(3), vel(3), quat_wxyz(4), ang_vel(3), fuel_frac(1), com_z_m(1),
        wind_mps(3), gimbal_rad(2), dynamic_pressure_kpa(1), altitude_agl_m(1)]`
    """

    metadata: ClassVar[dict[str, Any]] = {"render_modes": []}

    def __init__(
        self,
        *,
        planet: str = "earth",
        gravity_mps2: float | None = None,
        material_preset: str = "al_li_2195",
        propellant_fraction: float = 0.80,
        mean_wind_mps: tuple[float, float, float] = (0.0, 0.0, 0.0),
        turbulence_intensity: float = 0.0,
        max_seconds: float = 35.0,
        physics_dt_s: float = 0.005,
        control_substeps: int = 4,
        bounds: tuple[float, float, float] = (120.0, -5.0, 250.0),
        engine_cluster: str | int = "1_engine",
        engine_out_time_s: float | None = None,
        engine_out_index: int | None = None,
        pad_mode: str = "fixed",
        droneship_sea_state: float = 1.0,
        sensor_noise: bool = False,
        sensor_latency_steps: int = 1,
        enable_slosh: bool = True,
        use_ekf: bool = False,
        render_mode: str | None = None,
    ) -> None:
        if render_mode is not None:
            raise ValueError("this headless environment has no render modes")
        if physics_dt_s <= 0.0 or not math.isfinite(physics_dt_s):
            raise ValueError("physics_dt_s must be positive and finite")
        if control_substeps < 1:
            raise ValueError("control_substeps must be >= 1")
        if max_seconds <= 0.0 or not math.isfinite(max_seconds):
            raise ValueError("max_seconds must be positive and finite")
        if pad_mode not in _PAD_MODES:
            raise ValueError(f"pad_mode must be one of {_PAD_MODES}, got {pad_mode!r}")
        if sensor_latency_steps < 0:
            raise ValueError("sensor_latency_steps must be >= 0")

        self.physics_dt_s = float(physics_dt_s)
        self.control_substeps = int(control_substeps)
        self.control_dt_s = self.physics_dt_s * self.control_substeps
        self.max_seconds = float(max_seconds)
        self._horizon_steps = max(1, round(self.max_seconds / self.physics_dt_s))
        self.bounds = tuple(map(float, bounds))
        self._active_bounds = self.bounds

        # Default physics configuration (may be overridden per-episode in reset(options=...))
        self._default_planet = str(planet)
        self._default_gravity_override = gravity_mps2
        self._default_material_preset = str(material_preset)
        self._default_propellant_fraction = float(propellant_fraction)
        self._default_mean_wind = tuple(
            map(float, _finite_array(mean_wind_mps, "mean_wind_mps"))
        )
        self._default_turbulence = float(turbulence_intensity)
        self._default_engine_cluster = get_engine_cluster_preset(engine_cluster).key
        self._default_engine_out_time_s = (
            None if engine_out_time_s is None else float(engine_out_time_s)
        )
        self._default_engine_out_index = (
            None if engine_out_index is None else int(engine_out_index)
        )
        self._default_pad_mode = str(pad_mode)
        self._default_droneship_sea_state = float(droneship_sea_state)
        self._default_sensor_noise = bool(sensor_noise)
        self._default_sensor_latency_steps = int(sensor_latency_steps)
        self._default_enable_slosh = bool(enable_slosh)
        self._default_use_ekf = bool(use_ekf)

        # Load MuJoCo model
        xml = (
            files("apogee")
            .joinpath("assets/rocket_realistic.xml")
            .read_text(encoding="utf-8")
        )
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.model.opt.timestep = self.physics_dt_s
        self.data = mujoco.MjData(self.model)
        self._const_data = mujoco.MjData(self.model)
        self.rocket = self.model.body("rocket").id
        self._pad_body_id = self.model.body("pad_body").id
        self._ground_geom_id = self.model.geom("ground").id
        self._foot_geom_ids = tuple(
            self.model.geom(name).id for name in _FOOT_GEOM_NAMES
        )

        # Instantiate physics subsystems
        self.vehicle_spec: VehicleSpec = build_vehicle_spec(
            self._default_material_preset,
            engine_cluster=self._default_engine_cluster,
        )
        self.atmosphere = AtmosphereModel(
            self._default_planet, gravity_override_mps2=self._default_gravity_override
        )
        self.gravity = GravityModel(
            self._default_planet, gravity_override_mps2=self._default_gravity_override
        )
        self.wind = WindModel(
            self._default_mean_wind,
            turbulence_intensity=self._default_turbulence,
        )
        self.aerodynamics = AerodynamicsModel(self.vehicle_spec)
        self.propulsion = PropulsionModel(
            self.vehicle_spec, engine_cluster=self._default_engine_cluster
        )
        self.slosh = PropellantSloshModel(self.vehicle_spec)
        self.thermal = ThermalAndLoadModel(self.vehicle_spec)
        self.droneship = DroneshipMotionModel(
            sea_state_scale=self._default_droneship_sea_state, seed=0
        )

        # Spaces
        self.action_space = spaces.Box(-1.0, 1.0, (4,), dtype=np.float32)
        limit = float(np.finfo(np.float32).max)
        low = np.full(22, -limit, dtype=np.float32)
        high = np.full(22, limit, dtype=np.float32)
        low[6:10] = -1.0
        high[6:10] = 1.0
        low[13] = 0.0
        high[13] = 1.0
        low[20] = 0.0
        self.observation_space = spaces.Box(low, high, dtype=np.float32)

        # Landing criteria
        self.max_vertical_speed_m_s = 3.0
        self.max_horizontal_speed_m_s = 1.5
        self.max_landing_tilt_rad = math.radians(12.0)
        self.max_angular_speed_rad_s = 0.6
        self.stable_contact_s = 0.6

        # Active episode configuration & state
        self._pad_mode: str = self._default_pad_mode
        self._pad_pose: DroneshipPose = DroneshipMotionModel.fixed_pose(0.0)
        self._engine_out_time_s: float | None = self._default_engine_out_time_s
        self._engine_out_index: int | None = self._default_engine_out_index
        self._engine_out_triggered: bool = False
        self._enable_slosh: bool = self._default_enable_slosh
        self._sensor_noise: bool = self._default_sensor_noise
        self._sensor_latency_steps: int = self._default_sensor_latency_steps
        self._use_ekf: bool = self._default_use_ekf
        self._sensor_rng: np.random.Generator = np.random.default_rng(0)
        self._sensor_buffer: deque[np.ndarray] = deque()
        self.sensor_suite: SensorSuite = SensorSuite(
            SensorConfig(gps_latency_ticks=self._default_sensor_latency_steps),
            seed=0,
        )
        self.ekf: NavigationEKF = NavigationEKF(
            EKFConfig(
                foot_z_m=self.vehicle_spec.foot_z_m,
                foot_span_m=self.vehicle_spec.foot_radius_m,
                foot_radius_m=_FOOT_RADIUS_M,
            )
        )
        self._last_ekf_state: EKFState | None = None
        self._prev_ang_vel_body = np.zeros(3, dtype=np.float64)

        self._done = True
        self._steps = 0
        self._settled_s = 0.0
        self._support_start_step: int | None = None
        self._leg_deploy = 0.0
        self._prev_action = np.zeros(4, dtype=np.float64)
        self._mass_props: MassProperties = compute_mass_properties(
            self.vehicle_spec,
            self.vehicle_spec.lox_tank.max_propellant_kg,
            self.vehicle_spec.rp1_tank.max_propellant_kg,
        )
        self._last_physics: dict[str, Any] = {}
        self._last_ground_contact_n = 0.0
        self._prev_potential = 0.0

    def inject_engine_out(self, engine_index: int | None = None) -> int:
        """Fail a rocket engine mid-flight and return the failed engine index."""
        health = self.propulsion.engine_health
        if engine_index is None:
            # Prefer an outer engine (index >= 1) in multi-engine clusters for asymmetric torque
            outer = [i for i in range(1, len(health)) if health[i]]
            if outer:
                idx = outer[0]
            else:
                active = [i for i, ok in enumerate(health) if ok]
                idx = active[0] if active else 0
        else:
            idx = int(engine_index)
        self.propulsion.kill_engine(idx)
        return idx

    def inject_gust(
        self,
        gust_world_mps: tuple[float, float, float] | np.ndarray,
        *,
        decay_time_s: float | None = None,
    ) -> np.ndarray:
        """Inject an instantaneous 3D crosswind gust impulse into the live wind model."""
        return self.wind.inject_gust(gust_world_mps, decay_time_s=decay_time_s)

    def inject_sensor_fault(
        self,
        kind: str,
        *,
        duration_ticks: int | None = None,
    ) -> dict[str, Any]:
        """Inject or clear a navigation sensor fault (``gps_blackout``, ``imu_spike``, ``restore``)."""
        result = self.sensor_suite.inject_fault(kind, duration_ticks=duration_ticks)
        if self._use_ekf and self._last_physics:
            self._last_physics["gps_healthy"] = bool(result["gps_healthy"])
            self._last_physics["imu_healthy"] = bool(result["imu_healthy"])
        return result

    def _rotation_matrix(self) -> np.ndarray:
        return self.data.xmat[self.rocket].reshape(3, 3).copy()

    def _canonical_quat(self) -> np.ndarray:
        q = self.data.qpos[3:7].copy()
        norm = float(np.linalg.norm(q))
        if not math.isfinite(norm) or norm == 0.0:
            raise RuntimeError("invalid simulation quaternion")
        q /= norm
        for v in q:
            if v != 0.0:
                if v < 0.0:
                    q *= -1.0
                break
        return q

    def _body_velocities_world(self) -> tuple[np.ndarray, np.ndarray]:
        vel6 = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(
            self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.rocket, vel6, 0
        )
        # MuJoCo objectVelocity returns [ang_vel(3), lin_vel(3)] in world frame.
        return vel6[3:6].copy(), vel6[0:3].copy()

    def _altitude_agl(self) -> float:
        pad_pos = self._pad_pose.position_m
        pad_up = self._pad_pose.rot_pad_to_world[:, 2]
        min_clearance = float("inf")
        for gid in self._foot_geom_ids:
            foot_center = self.data.geom_xpos[gid]
            clearance = float(np.dot(foot_center - pad_pos, pad_up)) - _FOOT_RADIUS_M
            min_clearance = min(min_clearance, clearance)
        return max(0.0, min_clearance)

    def _tilt_rad(self) -> float:
        rot = self._rotation_matrix()
        cos_tilt = min(1.0, max(-1.0, float(rot[2, 2])))
        return math.acos(cos_tilt)

    def _update_leg_deploy(self, altitude_agl_m: float) -> float:
        # Deploy landing legs smoothly between 25 m and 12 m AGL; latch once deployed.
        if altitude_agl_m <= 12.0:
            target = 1.0
        elif altitude_agl_m >= 25.0:
            target = 0.0
        else:
            target = (25.0 - altitude_agl_m) / 13.0
        self._leg_deploy = max(self._leg_deploy, target)
        return self._leg_deploy

    def _environment_metadata(self) -> dict[str, Any]:
        return {
            "planet": self.atmosphere.planet.key,
            "planet_name": self.atmosphere.planet.name,
            "gravity_surface_mps2": self.gravity.g0_mps2,
            "sea_level_density_kgm3": self.atmosphere.planet.sea_level_density_kgm3,
            "mean_wind_mps": [float(v) for v in self.wind.mean_wind_world_mps],
            "turbulence_intensity": self.wind.turbulence_intensity,
            "pad_mode": self._pad_mode,
            "sensor_noise": self._sensor_noise,
            "use_ekf": self._use_ekf,
        }

    def _pad_pose_dict(self) -> dict[str, Any]:
        return {
            "position_m": [float(v) for v in self._pad_pose.position_m],
            "orientation_wxyz": [float(v) for v in self._pad_pose.orientation_wxyz],
        }

    def _clean_obs(self) -> np.ndarray:
        pos = self.data.qpos[:3].copy()
        lin_vel, ang_vel = self._body_velocities_world()
        quat = self._canonical_quat()
        alt_agl = self._altitude_agl()
        wind = self.wind.wind_at(alt_agl)
        q_kpa = float(self._last_physics.get("dynamic_pressure_pa", 0.0)) / 1000.0
        obs = np.concatenate(
            (
                pos,
                lin_vel,
                quat,
                ang_vel,
                np.array(
                    [
                        self._mass_props.propellant_fraction,
                        float(self._mass_props.com_body_m[2]),
                    ],
                    dtype=np.float64,
                ),
                wind,
                self.propulsion.gimbal_rad,
                np.array([q_kpa, alt_agl], dtype=np.float64),
            )
        ).astype(np.float32)
        if not np.isfinite(obs).all():
            raise RuntimeError("simulation produced non-finite observation")
        return obs

    def _apply_sensor_model(
        self, clean_obs: np.ndarray, *, reset: bool = False
    ) -> np.ndarray:
        if not self._sensor_noise:
            return clean_obs
        noisy = clean_obs.astype(np.float64, copy=True)
        # Radar/GPS position & velocity noise
        noisy[0:3] += self._sensor_rng.normal(0.0, 0.12, size=3)
        noisy[3:6] += self._sensor_rng.normal(0.0, 0.08, size=3)
        # IMU attitude quaternion perturbation (re-normalized)
        noisy[6:10] += self._sensor_rng.normal(0.0, 0.004, size=4)
        q_norm = float(np.linalg.norm(noisy[6:10]))
        if q_norm > 1e-8:
            noisy[6:10] /= q_norm
        else:
            noisy[6:10] = np.array([1.0, 0.0, 0.0, 0.0])
        # IMU gyroscope noise
        noisy[10:13] += self._sensor_rng.normal(0.0, 0.012, size=3)
        # Radar altimeter & pitot dynamic pressure noise (clamped nonnegative)
        noisy[20] = max(0.0, noisy[20] + float(self._sensor_rng.normal(0.0, 0.02)))
        noisy[21] = max(0.0, noisy[21] + float(self._sensor_rng.normal(0.0, 0.10)))
        noisy[13] = float(np.clip(noisy[13], 0.0, 1.0))
        noisy_f32 = noisy.astype(np.float32)

        latency = self._sensor_latency_steps
        if reset or latency <= 0:
            self._sensor_buffer = deque(
                [noisy_f32.copy()] * (latency + 1), maxlen=latency + 1
            )
            return noisy_f32
        self._sensor_buffer.append(noisy_f32)
        return self._sensor_buffer[0].copy()

    def _build_physics_dict(
        self,
        *,
        mass_props: MassProperties,
        thrust_n: float,
        thrust_world: np.ndarray,
        gimbal_rad: np.ndarray,
        rcs_torque_body: np.ndarray,
        wind_world: np.ndarray,
        drag_world: np.ndarray,
        gravity_world: np.ndarray,
        cop_body: np.ndarray,
        dynamic_pressure_pa: float,
        air_density_kgm3: float,
        mach: float,
        nozzle_temp_k: float,
        leg_deploy: float,
        ground_contact_n: float,
        slosh_xy_m: np.ndarray,
        slosh_force_body_n: np.ndarray,
        engine_health: list[bool] | tuple[bool, ...],
        engine_throttles: np.ndarray | tuple[float, ...],
        chamber_pressure_pa: float,
        exit_pressure_pa: float,
        pressure_ratio: float,
        g_load: float,
        axial_g: float,
        lateral_g: float,
        stress_ratio: float,
        hull_temp_k: float,
        aero_heat_flux_w_m2: float,
        leg_stroke_m: float,
        sensor_obs: np.ndarray | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "mass_kg": float(mass_props.total_mass_kg),
            "propellant_kg": float(mass_props.propellant_mass_kg),
            "propellant_fraction": float(mass_props.propellant_fraction),
            "lox_fraction": float(mass_props.lox_fraction),
            "fuel_fraction": float(mass_props.rp1_fraction),
            "com_body_m": [float(v) for v in mass_props.com_body_m],
            "cop_body_m": [float(v) for v in cop_body],
            "inertia_diag_kgm2": [float(v) for v in mass_props.inertia_diag_kgm2],
            "thrust_n": float(thrust_n),
            "thrust_vector_world_n": [float(v) for v in thrust_world],
            "gimbal_rad": [float(v) for v in gimbal_rad],
            "rcs_torque_body_nm": [float(v) for v in rcs_torque_body],
            "wind_world_mps": [float(v) for v in wind_world],
            "drag_world_n": [float(v) for v in drag_world],
            "gravity_world_mps2": [float(v) for v in gravity_world],
            "dynamic_pressure_pa": float(dynamic_pressure_pa),
            "air_density_kgm3": float(air_density_kgm3),
            "mach": float(mach),
            "nozzle_temp_k": float(nozzle_temp_k),
            "leg_deploy": float(leg_deploy),
            "ground_contact_n": float(ground_contact_n),
            # Phase 2 extended research-grade physics telemetry
            "slosh_xy_m": [float(slosh_xy_m[0]), float(slosh_xy_m[1])],
            "slosh_force_body_n": [float(v) for v in slosh_force_body_n],
            "engine_health": [bool(h) for h in engine_health],
            "engine_throttles": [float(u) for u in engine_throttles],
            "chamber_pressure_pa": float(chamber_pressure_pa),
            "exit_pressure_pa": float(exit_pressure_pa),
            "pressure_ratio": float(pressure_ratio),
            "g_load": float(g_load),
            "axial_g": float(axial_g),
            "lateral_g": float(lateral_g),
            "stress_ratio": float(stress_ratio),
            "hull_temp_k": float(hull_temp_k),
            "aero_heat_flux_w_m2": float(aero_heat_flux_w_m2),
            "leg_stroke_m": float(leg_stroke_m),
            "pad_pos_m": [float(v) for v in self._pad_pose.position_m],
            "pad_quat_wxyz": [float(v) for v in self._pad_pose.orientation_wxyz],
            "pad_vel_mps": [float(v) for v in self._pad_pose.linear_vel_mps],
        }
        if sensor_obs is not None:
            payload["sensor_obs"] = [float(v) for v in sensor_obs]
        return payload

    def _shaping_potential(self) -> float:
        pos = self.data.qpos[:3] - self._pad_pose.position_m
        lin_vel, ang_vel = self._body_velocities_world()
        rel_vel = lin_vel - self._pad_pose.linear_vel_mps
        alt_agl = self._altitude_agl()
        r_xy = math.hypot(float(pos[0]), float(pos[1]))
        tilt = self._tilt_rad()

        v_xy_target = np.clip(-0.35 * pos[:2], -8.0, 8.0)
        v_z_target = -min(12.0, 0.28 * alt_agl + 0.6)
        v_target = np.array([v_xy_target[0], v_xy_target[1], v_z_target])
        vel_err = float(np.linalg.norm(rel_vel - v_target))
        ang_rate = float(np.linalg.norm(ang_vel))

        return (
            -0.35 * r_xy - 0.25 * alt_agl - 0.40 * vel_err - 6.0 * tilt - 1.5 * ang_rate
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        opts = {} if options is None else options
        if not isinstance(opts, dict) or set(opts) - _ALLOWED_OPTIONS:
            raise ValueError(
                f"unknown reset options: {sorted(set(opts) - _ALLOWED_OPTIONS)}"
            )
        scenario = opts.get("scenario", "train")
        if not isinstance(scenario, str) or scenario not in _SCENARIOS:
            raise ValueError(f"scenario must be one of {_SCENARIOS}")

        super().reset(seed=seed)

        planet = opts.get("planet", self._default_planet)
        gravity_override = opts.get("gravity_mps2", self._default_gravity_override)
        material_preset = opts.get("material_preset", self._default_material_preset)

        # Scenario-specific defaults for Phase 2 features
        scenario_cluster: str | int = self._default_engine_cluster
        scenario_pad_mode = self._default_pad_mode
        scenario_engine_out_t = self._default_engine_out_time_s
        scenario_engine_out_idx = self._default_engine_out_index
        scenario_sensor_noise = self._default_sensor_noise
        scenario_prop_frac = self._default_propellant_fraction
        initial_hull_temp_k: float | None = None

        default_wind = self._default_mean_wind
        default_turb = self._default_turbulence
        if scenario == "debug":
            pos_default: Any = (0.0, 0.0, 42.2)
            vel_default: Any = (0.0, 0.0, -5.0)
            att_default: Any = (0.0, 0.0, 0.0)
            default_wind = (0.0, 0.0, 0.0)
            default_turb = 0.0
        elif scenario == "windy":
            pos_default = ((-10.0, -10.0, 47.2), (10.0, 10.0, 62.2))
            vel_default = ((-3.0, -3.0, -12.0), (3.0, 3.0, -5.0))
            att_default = ((-0.12, -0.12, -0.2), (0.12, 0.12, 0.2))
            default_wind = (8.0, -4.0, 0.0)
            default_turb = 2.5
        elif scenario == "hover_slam":
            pos_default = ((-8.0, -8.0, 67.2), (8.0, 8.0, 77.2))
            vel_default = ((-2.0, -2.0, -20.0), (2.0, 2.0, -14.0))
            att_default = ((-0.08, -0.08, -0.15), (0.08, 0.08, 0.15))
        elif scenario == "evaluation":
            pos_default = ((-10.0, -10.0, 47.2), (10.0, 10.0, 62.2))
            vel_default = ((-3.5, -3.5, -12.0), (3.5, 3.5, -5.0))
            att_default = ((-0.14, -0.14, -0.25), (0.14, 0.14, 0.25))
        elif scenario == "droneship":
            scenario_pad_mode = "droneship"
            pos_default = ((-8.0, -8.0, 47.2), (8.0, 8.0, 60.2))
            vel_default = ((-2.5, -2.5, -11.0), (2.5, 2.5, -5.0))
            att_default = ((-0.10, -0.10, -0.15), (0.10, 0.10, 0.15))
            default_wind = (6.0, -3.0, 0.0)
            default_turb = 2.0
        elif scenario == "engine_out":
            scenario_cluster = "9_engine_octaweb"
            scenario_engine_out_t = 2.0
            scenario_engine_out_idx = 1
            pos_default = ((-6.0, -6.0, 52.2), (6.0, 6.0, 64.2))
            vel_default = ((-2.0, -2.0, -12.0), (2.0, 2.0, -6.0))
            att_default = ((-0.08, -0.08, -0.15), (0.08, 0.08, 0.15))
            default_wind = (4.0, -2.0, 0.0)
            default_turb = 1.2
        elif scenario == "reentry_burn":
            scenario_cluster = "3_engine"
            scenario_prop_frac = 0.90
            initial_hull_temp_k = 540.0
            pos_default = ((-18.0, -18.0, 1100.0), (18.0, 18.0, 1300.0))
            vel_default = ((-10.0, -10.0, -260.0), (10.0, 10.0, -220.0))
            att_default = ((-0.06, -0.06, -0.10), (0.06, 0.06, 0.10))
            default_wind = (6.0, -3.0, 0.0)
            default_turb = 1.5
        elif scenario == "sensor_noisy":
            scenario_sensor_noise = True
            pos_default = ((-8.0, -8.0, 44.2), (8.0, 8.0, 56.2))
            vel_default = ((-2.5, -2.5, -10.0), (2.5, 2.5, -4.0))
            att_default = ((-0.10, -0.10, -0.15), (0.10, 0.10, 0.15))
            default_wind = (5.0, -3.0, 0.0)
            default_turb = 1.5
        else:  # "train"
            pos_default = ((-8.0, -8.0, 37.2), (8.0, 8.0, 52.2))
            vel_default = ((-3.0, -3.0, -10.0), (3.0, 3.0, -3.0))
            att_default = ((-0.12, -0.12, -0.2), (0.12, 0.12, 0.2))

        prop_frac = float(opts.get("propellant_fraction", scenario_prop_frac))
        cluster_key = get_engine_cluster_preset(
            opts.get("engine_cluster", scenario_cluster)
        ).key
        self._pad_mode = str(opts.get("pad_mode", scenario_pad_mode))
        if self._pad_mode not in _PAD_MODES:
            raise ValueError(
                f"pad_mode must be one of {_PAD_MODES}, got {self._pad_mode!r}"
            )
        sea_state = float(
            opts.get("droneship_sea_state", self._default_droneship_sea_state)
        )
        eo_time = opts.get("engine_out_time_s", scenario_engine_out_t)
        self._engine_out_time_s = None if eo_time is None else float(eo_time)
        eo_idx = opts.get("engine_out_index", scenario_engine_out_idx)
        self._engine_out_index = None if eo_idx is None else int(eo_idx)
        self._engine_out_triggered = False
        self._sensor_noise = bool(opts.get("sensor_noise", scenario_sensor_noise))
        self._sensor_latency_steps = int(
            opts.get("sensor_latency_steps", self._default_sensor_latency_steps)
        )
        if self._sensor_latency_steps < 0:
            raise ValueError("sensor_latency_steps must be >= 0")
        self._enable_slosh = bool(opts.get("enable_slosh", self._default_enable_slosh))
        self._use_ekf = bool(opts.get("use_ekf", self._default_use_ekf))

        # Rebuild vehicle/subsystems if material preset or engine cluster changed
        if (
            material_preset != self.vehicle_spec.material_preset
            or cluster_key != self.vehicle_spec.engine_cluster
        ):
            self.vehicle_spec = build_vehicle_spec(
                material_preset, engine_cluster=cluster_key
            )
            self.aerodynamics = AerodynamicsModel(self.vehicle_spec)
            self.propulsion = PropulsionModel(
                self.vehicle_spec, engine_cluster=cluster_key
            )
            self.slosh = PropellantSloshModel(self.vehicle_spec)
            self.thermal = ThermalAndLoadModel(self.vehicle_spec)

        self.atmosphere = AtmosphereModel(
            planet, gravity_override_mps2=gravity_override
        )
        self.gravity = GravityModel(planet, gravity_override_mps2=gravity_override)

        xy_lim, z_lo, z_hi = self.bounds
        if scenario == "reentry_burn":
            self._active_bounds = (max(xy_lim, 300.0), z_lo, max(z_hi, 2200.0))
        else:
            self._active_bounds = self.bounds
        b_xy, b_zlo, b_zhi = self._active_bounds

        pos_interval = _interval(
            opts.get("position", pos_default),
            "position",
            (-b_xy, -b_xy, b_zlo),
            (b_xy, b_xy, b_zhi),
        )
        vel_interval = _interval(
            opts.get("velocity", vel_default),
            "velocity",
            -1200.0,
            1200.0,
        )
        att_interval = _interval(
            opts.get("attitude", att_default),
            "attitude",
            -math.pi,
            math.pi,
        )

        def _sample(interval: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
            lo, hi = interval
            return (
                lo.copy() if np.array_equal(lo, hi) else self.np_random.uniform(lo, hi)
            )

        mean_wind = opts.get("mean_wind_mps", default_wind)
        turb = float(opts.get("turbulence_intensity", default_turb))
        wind_seed = int(self.np_random.integers(0, 2**31 - 1))
        self.wind.reset(
            seed=wind_seed,
            mean_wind_world_mps=mean_wind,
            turbulence_intensity=turb,
        )

        # Configure stationary pad or moving offshore drone ship
        if self._pad_mode == "droneship":
            ds_seed = int(self.np_random.integers(0, 2**31 - 1))
            self.droneship.reset(seed=ds_seed, sea_state_scale=sea_state)
            self._pad_pose = self.droneship.pose_at(0.0)
            self.model.geom_pos[self._ground_geom_id, 2] = -3.0
        else:
            self._pad_pose = DroneshipMotionModel.fixed_pose(0.0)
            self.model.geom_pos[self._ground_geom_id, 2] = -0.10

        sensor_seed = int(self.np_random.integers(0, 2**31 - 1))
        self._sensor_rng = np.random.default_rng(sensor_seed)
        self._sensor_buffer.clear()
        self.sensor_suite = SensorSuite(
            SensorConfig(gps_latency_ticks=self._sensor_latency_steps),
            seed=sensor_seed,
        )
        self.ekf = NavigationEKF(
            EKFConfig(
                foot_z_m=self.vehicle_spec.foot_z_m,
                foot_span_m=self.vehicle_spec.foot_radius_m,
                foot_radius_m=_FOOT_RADIUS_M,
            )
        )
        self._last_ekf_state = None

        self._done = True
        mujoco.mj_resetData(self.model, self.data)
        DroneshipMotionModel.sync_mujoco_mocap(
            self.model, self.data, self._pad_body_id, self._pad_pose
        )
        self.data.qpos[:3] = _sample(pos_interval)
        self.data.qvel[:3] = _sample(vel_interval)
        mujoco.mju_euler2Quat(
            self.data.qpos[3:7], np.ascontiguousarray(_sample(att_interval)), "xyz"
        )
        self.data.xfrc_applied[:] = 0.0

        # Initialize propulsion, slosh, thermal, mass properties, and MuJoCo inertial parameters
        alt_init = max(0.0, float(self.data.qpos[2]) + self.vehicle_spec.foot_z_m)
        atmo0 = self.atmosphere.sample(alt_init)
        self.propulsion.reset(
            propellant_fraction=prop_frac,
            initial_throttle=0.0,
            ambient_temp_k=atmo0.temperature_k,
        )
        self.slosh.reset()
        self.thermal.reset(
            ambient_temp_k=atmo0.temperature_k,
            initial_hull_temp_k=initial_hull_temp_k,
        )
        self._mass_props = compute_mass_properties(
            self.vehicle_spec,
            self.propulsion.lox_kg,
            self.propulsion.rp1_kg,
        )
        self.model.opt.gravity[:] = self.gravity.vector_world_at(alt_init)
        sync_mujoco_mass_properties(
            self.model,
            self.data,
            self.rocket,
            self._mass_props,
            scratch_data=self._const_data,
        )
        mujoco.mj_forward(self.model, self.data)
        if self.data.ncon:
            raise ValueError("reset state intersects the pad or ground")

        self._steps = 0
        self._settled_s = 0.0
        self._support_start_step = None
        self._leg_deploy = 0.0
        self._prev_action = np.zeros(4, dtype=np.float64)
        self._last_ground_contact_n = 0.0
        self._prev_ang_vel_body = np.zeros(3, dtype=np.float64)

        alt_agl = self._altitude_agl()
        self._update_leg_deploy(alt_agl)
        rot = self._rotation_matrix()
        lin_vel, ang_vel_w = self._body_velocities_world()
        ang_vel_b = rot.T @ ang_vel_w
        self._prev_ang_vel_body = ang_vel_b.copy()
        wind0 = self.wind.wind_at(alt_agl)
        aero0 = self.aerodynamics.compute(
            vel_world_mps=lin_vel,
            ang_vel_body_radps=ang_vel_b,
            rot_body_to_world=rot,
            wind_world_mps=wind0,
            atmo=atmo0,
            com_body_m=self._mass_props.com_body_m,
            leg_deploy=self._leg_deploy,
            sutton_graves_k=self.atmosphere.planet.sutton_graves_k,
        )
        airspeed0 = float(np.linalg.norm(aero0.relative_vel_world_mps))
        thermal0 = self.thermal.step(
            dt_s=0.0,
            air_density_kgm3=atmo0.density_kgm3,
            airspeed_mps=airspeed0,
            ambient_temp_k=atmo0.temperature_k,
            throttle=0.0,
            total_mass_kg=self._mass_props.total_mass_kg,
            thrust_body_n=np.zeros(3),
            aero_force_body_n=aero0.force_body_n,
            bending_torque_body_nm=aero0.torque_body_nm,
            ground_contact_n=0.0,
            leg_deploy=self._leg_deploy,
            sutton_graves_k=self.atmosphere.planet.sutton_graves_k,
        )
        self._last_physics = self._build_physics_dict(
            mass_props=self._mass_props,
            thrust_n=0.0,
            thrust_world=np.zeros(3),
            gimbal_rad=self.propulsion.gimbal_rad,
            rcs_torque_body=np.zeros(3),
            wind_world=wind0,
            drag_world=aero0.force_world_n,
            gravity_world=self.gravity.vector_world_at(alt_agl),
            cop_body=aero0.cop_body_m,
            dynamic_pressure_pa=aero0.dynamic_pressure_pa,
            air_density_kgm3=atmo0.density_kgm3,
            mach=aero0.mach,
            nozzle_temp_k=thermal0.nozzle_temp_k,
            leg_deploy=self._leg_deploy,
            ground_contact_n=0.0,
            slosh_xy_m=np.zeros(2),
            slosh_force_body_n=np.zeros(3),
            engine_health=self.propulsion.engine_health,
            engine_throttles=self.propulsion.engine_throttles,
            chamber_pressure_pa=self.propulsion.chamber_pressure_pa,
            exit_pressure_pa=self.propulsion.exit_pressure_pa,
            pressure_ratio=self.propulsion.pressure_ratio,
            g_load=thermal0.g_load,
            axial_g=thermal0.axial_g,
            lateral_g=thermal0.lateral_g,
            stress_ratio=thermal0.stress_ratio,
            hull_temp_k=thermal0.hull_temp_k,
            aero_heat_flux_w_m2=thermal0.aero_heat_flux_w_m2,
            leg_stroke_m=thermal0.leg_stroke_m,
        )
        clean_obs = self._clean_obs()
        if self._use_ekf:
            spec_force_b0 = aero0.force_body_n / max(
                1.0, self._mass_props.total_mass_kg
            )
            reading0 = self.sensor_suite.sample(
                time_s=0.0,
                dt_s=0.0,
                pos_world_m=self.data.qpos[:3].copy(),
                vel_world_mps=lin_vel,
                quat_wxyz=self._canonical_quat(),
                ang_vel_body_radps=ang_vel_b,
                specific_force_body_mps2=spec_force_b0,
                alt_agl_m=alt_agl,
                dynamic_pressure_kpa=aero0.dynamic_pressure_pa / 1000.0,
                fuel_frac=self._mass_props.propellant_fraction,
                com_z_m=float(self._mass_props.com_body_m[2]),
                gimbal_rad=self.propulsion.gimbal_rad,
                is_reset=True,
            )
            ekf0 = self.ekf.reset(
                pos_world_m=reading0.gps_pos_world_m,
                vel_world_mps=reading0.gps_vel_world_mps,
                quat_wxyz=self._canonical_quat(),
                ang_vel_body_radps=reading0.gyro_body_radps,
                gravity_world_mps2=self.gravity.vector_world_at(alt_agl),
            )
            self._last_ekf_state = ekf0
            obs = self.ekf.to_observation(
                fuel_frac=reading0.fuel_frac,
                com_z_m=reading0.com_z_m,
                gimbal_rad=reading0.gimbal_rad,
                dynamic_pressure_kpa=reading0.dynamic_pressure_kpa,
                pad_pos_world_m=self._pad_pose.position_m,
                pad_up_world=self._pad_pose.rot_pad_to_world[:, 2],
            )
            pos_true0 = self.data.qpos[:3].copy()
            self._last_physics.update(
                {
                    "ekf_pos_m": [float(v) for v in ekf0.pos_world_m],
                    "ekf_pos_error_m": float(
                        np.linalg.norm(ekf0.pos_world_m - pos_true0)
                    ),
                    "ekf_vel_error_mps": float(
                        np.linalg.norm(ekf0.vel_world_mps - lin_vel)
                    ),
                    "ekf_sigma_m": [float(v) for v in ekf0.pos_sigma_m],
                    "ekf_wind_est_mps": [float(v) for v in ekf0.wind_est_mps],
                    "gps_healthy": bool(reading0.gps_healthy),
                    "imu_healthy": bool(reading0.imu_healthy),
                }
            )
        else:
            obs = self._apply_sensor_model(clean_obs, reset=True)
            self._last_physics.update(
                {
                    "ekf_pos_m": [float(v) for v in self.data.qpos[:3]],
                    "ekf_pos_error_m": 0.0,
                    "ekf_vel_error_mps": 0.0,
                    "ekf_sigma_m": [0.0, 0.0, 0.0],
                    "ekf_wind_est_mps": [float(v) for v in wind0],
                    "gps_healthy": True,
                    "imu_healthy": True,
                }
            )
        self._last_physics["sensor_obs"] = [float(v) for v in obs]

        self._prev_potential = self._shaping_potential()
        self._done = False
        return obs, {
            "outcome": None,
            "time": 0.0,
            "scenario": scenario,
            "pad": self._pad_pose_dict(),
            "vehicle": self.vehicle_spec.to_metadata(),
            "environment": self._environment_metadata(),
            "physics": dict(self._last_physics),
        }

    def _classify(self) -> tuple[str | None, float]:
        leg_pad = False
        support_force = 0.0
        pad_rot = self._pad_pose.rot_pad_to_world
        pad_up = pad_rot[:, 2]

        for idx, contact in enumerate(self.data.contact[: self.data.ncon]):
            names = {self.model.geom(i).name for i in (contact.geom1, contact.geom2)}
            if "ground" in names or "rocket_body" in names or "rocket_nozzle" in names:
                force = np.zeros(6)
                mujoco.mj_contactForce(self.model, self.data, idx, force)
                return "crashed", max(0.0, float(force[0]))
            if "pad" in names and any(n.startswith("foot_") for n in names):
                normal_align = abs(float(np.dot(contact.frame[:3], pad_up)))
                if normal_align < 1.0 - 1e-3:
                    return "crashed", support_force
                leg_pad = True
                force = np.zeros(6)
                mujoco.mj_contactForce(self.model, self.data, idx, force)
                support_force += max(0.0, float(force[0]))

        if leg_pad:
            pos = self.data.qpos[:3]
            lin_vel, ang_vel = self._body_velocities_world()
            rot = self._rotation_matrix()
            rel_pos_pad = pad_rot.T @ (pos - self._pad_pose.position_m)
            r_xy = math.hypot(float(rel_pos_pad[0]), float(rel_pos_pad[1]))

            # Deck surface velocity directly beneath the rocket footpads
            foot_world = pos + rot @ np.array(
                [0.0, 0.0, self.vehicle_spec.foot_z_m], dtype=np.float64
            )
            pad_surf_vel = self._pad_pose.linear_vel_mps + np.cross(
                self._pad_pose.angular_vel_world_radps,
                foot_world - self._pad_pose.position_m,
            )
            v_rel_pad = pad_rot.T @ (lin_vel - pad_surf_vel)
            v_xy = math.hypot(float(v_rel_pad[0]), float(v_rel_pad[1]))
            v_z = abs(float(v_rel_pad[2]))

            cos_rel_tilt = min(1.0, max(-1.0, float(np.dot(rot[:, 2], pad_up))))
            rel_tilt = math.acos(cos_rel_tilt)
            rel_ang_speed = float(
                np.linalg.norm(ang_vel - self._pad_pose.angular_vel_world_radps)
            )
            if (
                r_xy > _PAD_RADIUS_M
                or v_xy > self.max_horizontal_speed_m_s
                or v_z > self.max_vertical_speed_m_s
                or rel_tilt > self.max_landing_tilt_rad
                or rel_ang_speed > self.max_angular_speed_rad_s
            ):
                return "crashed", support_force

        min_support = (
            0.15 * self._mass_props.total_mass_kg * self.gravity.magnitude_at(0.0)
        )
        if leg_pad and support_force >= min_support:
            if self._support_start_step is None:
                self._support_start_step = self._steps
            self._settled_s = (
                self._steps - self._support_start_step
            ) * self.physics_dt_s
        else:
            self._support_start_step = None
            self._settled_s = 0.0

        if self._settled_s >= self.stable_contact_s - 1e-9:
            return "landed", support_force

        xy_lim, z_lo, z_hi = self._active_bounds
        x, y, z = map(float, self.data.qpos[:3])
        if abs(x) > xy_lim or abs(y) > xy_lim or not z_lo <= z <= z_hi:
            return "out_of_bounds", support_force
        if self._steps >= self._horizon_steps:
            return "timeout", support_force
        return None, support_force

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._done:
            raise RuntimeError("reset is required before stepping a new episode")
        act = _finite_array(action, "action")
        if act.shape != (4,) or np.any(np.abs(act) > 1.0):
            raise ValueError("action must be four finite values within [-1, 1]")

        self._done = True
        start_time = float(self.data.time)
        outcome: str | None = None
        support_force = 0.0
        total_dm_burned = 0.0
        spec_force_body_accum = np.zeros(3, dtype=np.float64)
        thrust_body_accum = np.zeros(3, dtype=np.float64)
        spec_force_substeps = 0
        last_air_density = self.atmosphere.planet.sea_level_density_kgm3
        last_g_world = self.gravity.vector_world_at(0.0)

        for _ in range(self.control_substeps):
            # Trigger scheduled mid-flight engine failure if configured
            if (
                self._engine_out_time_s is not None
                and not self._engine_out_triggered
                and float(self.data.time) >= self._engine_out_time_s - 1e-9
            ):
                self.inject_engine_out(self._engine_out_index)
                self._engine_out_triggered = True

            # Advance offshore drone ship mocap deck pose
            if self._pad_mode == "droneship":
                t_next = float(self.data.time) + self.physics_dt_s
                self._pad_pose = self.droneship.pose_at(t_next)
                DroneshipMotionModel.sync_mujoco_mocap(
                    self.model, self.data, self._pad_body_id, self._pad_pose
                )

            alt_agl = self._altitude_agl()
            self._update_leg_deploy(alt_agl)
            atmo = self.atmosphere.sample(alt_agl)
            g_world = self.gravity.vector_world_at(alt_agl)
            self.model.opt.gravity[:] = g_world

            self.wind.step(self.physics_dt_s)
            wind_world = self.wind.wind_at(alt_agl)

            rot = self._rotation_matrix()
            lin_vel, ang_vel_w = self._body_velocities_world()
            ang_vel_b = rot.T @ ang_vel_w
            ang_accel_b = np.clip(
                (ang_vel_b - self._prev_ang_vel_body) / self.physics_dt_s,
                -15.0,
                15.0,
            )
            self._prev_ang_vel_body = ang_vel_b.copy()

            prop_out = self.propulsion.step(
                dt_s=self.physics_dt_s,
                action=act,
                ambient_pressure_pa=atmo.pressure_pa,
                ambient_temp_k=atmo.temperature_k,
                com_body_m=self._mass_props.com_body_m,
                altitude_agl_m=alt_agl,
                rot_body_to_world=rot,
            )
            total_dm_burned += prop_out.dm_burned_kg

            aero_out = self.aerodynamics.compute(
                vel_world_mps=lin_vel,
                ang_vel_body_radps=ang_vel_b,
                rot_body_to_world=rot,
                wind_world_mps=wind_world,
                atmo=atmo,
                com_body_m=self._mass_props.com_body_m,
                leg_deploy=self._leg_deploy,
                sutton_graves_k=self.atmosphere.planet.sutton_graves_k,
            )

            # Update 2-axis propellant slosh & 3D CoM/inertia conservation
            if self._enable_slosh:
                proper_accel_b = (
                    prop_out.thrust_vector_body_n
                    + aero_out.force_body_n
                    + np.array([0.0, 0.0, self._last_ground_contact_n])
                ) / max(1.0, self._mass_props.total_mass_kg)
                slosh_out = self.slosh.step(
                    dt_s=self.physics_dt_s,
                    lox_kg=prop_out.lox_kg,
                    rp1_kg=prop_out.rp1_kg,
                    total_mass_kg=self._mass_props.total_mass_kg,
                    com_z_m=float(self._mass_props.com_body_m[2]),
                    proper_accel_body_mps2=proper_accel_b,
                    ang_accel_body_radps2=ang_accel_b,
                )
                slosh_xy = slosh_out.slosh_xy_m
                slosh_force_b = slosh_out.slosh_force_body_n
                slosh_torque_b = slosh_out.slosh_torque_body_nm
                self._mass_props = compute_mass_properties(
                    self.vehicle_spec,
                    prop_out.lox_kg,
                    prop_out.rp1_kg,
                    lox_com_xy_m=slosh_out.lox_com_xy_m,
                    rp1_com_xy_m=slosh_out.rp1_com_xy_m,
                )
            else:
                slosh_xy = np.zeros(2, dtype=np.float64)
                slosh_force_b = np.zeros(3, dtype=np.float64)
                slosh_torque_b = np.zeros(3, dtype=np.float64)
                self._mass_props = compute_mass_properties(
                    self.vehicle_spec,
                    prop_out.lox_kg,
                    prop_out.rp1_kg,
                )

            sync_mujoco_mass_properties(
                self.model,
                self.data,
                self.rocket,
                self._mass_props,
                scratch_data=self._const_data,
            )

            # Apply total force & torque (about live 3D CoM xipos) in world coordinates
            total_force_world = (
                prop_out.thrust_vector_world_n
                + aero_out.force_world_n
                + rot @ slosh_force_b
            )
            total_torque_body = (
                prop_out.total_torque_body_nm + aero_out.torque_body_nm + slosh_torque_b
            )
            total_torque_world = rot @ total_torque_body
            self.data.xfrc_applied[self.rocket, 0:3] = total_force_world
            self.data.xfrc_applied[self.rocket, 3:6] = total_torque_world

            mujoco.mj_step(self.model, self.data)
            self._steps += 1
            mujoco.mj_forward(self.model, self.data)
            if self.data.warning.number.any():
                raise RuntimeError("MuJoCo warning during integration, reset required")

            outcome, support_force = self._classify()
            self._last_ground_contact_n = support_force

            spec_force_b_step = (
                prop_out.thrust_vector_body_n
                + aero_out.force_body_n
                + slosh_force_b
                + rot.T @ np.array([0.0, 0.0, support_force], dtype=np.float64)
            ) / max(1.0, self._mass_props.total_mass_kg)
            spec_force_body_accum += spec_force_b_step
            thrust_body_accum += prop_out.thrust_vector_body_n
            spec_force_substeps += 1
            last_air_density = atmo.density_kgm3
            last_g_world = g_world

            airspeed = float(np.linalg.norm(aero_out.relative_vel_world_mps))
            thermal_out = self.thermal.step(
                dt_s=self.physics_dt_s,
                air_density_kgm3=atmo.density_kgm3,
                airspeed_mps=airspeed,
                ambient_temp_k=atmo.temperature_k,
                throttle=prop_out.throttle,
                total_mass_kg=self._mass_props.total_mass_kg,
                thrust_body_n=prop_out.thrust_vector_body_n,
                aero_force_body_n=aero_out.force_body_n,
                bending_torque_body_nm=total_torque_body,
                ground_contact_n=support_force,
                leg_deploy=self._leg_deploy,
                sutton_graves_k=self.atmosphere.planet.sutton_graves_k,
            )

            self._last_physics = self._build_physics_dict(
                mass_props=self._mass_props,
                thrust_n=prop_out.thrust_n,
                thrust_world=prop_out.thrust_vector_world_n,
                gimbal_rad=prop_out.gimbal_rad,
                rcs_torque_body=prop_out.rcs_torque_body_nm,
                wind_world=wind_world,
                drag_world=aero_out.force_world_n,
                gravity_world=g_world,
                cop_body=aero_out.cop_body_m,
                dynamic_pressure_pa=aero_out.dynamic_pressure_pa,
                air_density_kgm3=atmo.density_kgm3,
                mach=aero_out.mach,
                nozzle_temp_k=thermal_out.nozzle_temp_k,
                leg_deploy=self._leg_deploy,
                ground_contact_n=support_force,
                slosh_xy_m=slosh_xy,
                slosh_force_body_n=slosh_force_b,
                engine_health=prop_out.engine_health,
                engine_throttles=prop_out.per_engine_throttle,
                chamber_pressure_pa=prop_out.chamber_pressure_pa,
                exit_pressure_pa=prop_out.exit_pressure_pa,
                pressure_ratio=prop_out.pressure_ratio,
                g_load=thermal_out.g_load,
                axial_g=thermal_out.axial_g,
                lateral_g=thermal_out.lateral_g,
                stress_ratio=thermal_out.stress_ratio,
                hull_temp_k=thermal_out.hull_temp_k,
                aero_heat_flux_w_m2=thermal_out.aero_heat_flux_w_m2,
                leg_stroke_m=thermal_out.leg_stroke_m,
            )
            if outcome is not None:
                break

        dt_elapsed = max(1e-6, float(self.data.time) - start_time)
        potential = self._shaping_potential()
        shaping_delta = potential - self._prev_potential
        self._prev_potential = potential

        tilt = self._tilt_rad()
        lin_vel, ang_vel = self._body_velocities_world()
        rel_pos = self.data.qpos[:3] - self._pad_pose.position_m
        rel_vel = lin_vel - self._pad_pose.linear_vel_mps
        action_delta = float(np.linalg.norm(act - self._prev_action))
        self._prev_action = act.copy()

        # Smooth dense reward: glideslope progress, upright attitude, fuel & actuator efficiency
        dense_reward = (
            shaping_delta
            + dt_elapsed
            * (
                0.5 * math.cos(tilt)
                - 0.8 * (tilt * tilt)
                - 0.15 * float(np.dot(ang_vel, ang_vel))
                - 0.08 * action_delta
            )
            - 0.015 * total_dm_burned
        )
        if self._settled_s > 0.0:
            dense_reward += 4.0 * dt_elapsed

        terminal_reward = 0.0
        if outcome == "landed":
            r_xy = math.hypot(float(rel_pos[0]), float(rel_pos[1]))
            vz = abs(float(rel_vel[2]))
            terminal_reward = (
                150.0
                + 30.0 * math.exp(-r_xy / 3.0)
                + 20.0 * math.exp(-vz / 1.0)
                + 20.0 * self._mass_props.propellant_fraction
            )
        elif outcome == "crashed":
            impact_speed = float(np.linalg.norm(rel_vel))
            terminal_reward = -100.0 - min(80.0, 3.0 * impact_speed)
        elif outcome == "out_of_bounds":
            terminal_reward = -100.0
        elif outcome == "timeout":
            terminal_reward = -40.0

        reward = float(dense_reward + terminal_reward)
        clean_obs = self._clean_obs()
        if self._use_ekf:
            pos_true = self.data.qpos[:3].copy()
            rot_now = self._rotation_matrix()
            ang_vel_b_now = rot_now.T @ ang_vel
            avg_spec_force_b = (
                spec_force_body_accum / spec_force_substeps
                if spec_force_substeps > 0
                else np.zeros(3, dtype=np.float64)
            )
            avg_thrust_b = (
                thrust_body_accum / spec_force_substeps
                if spec_force_substeps > 0
                else np.zeros(3, dtype=np.float64)
            )
            alt_agl_now = self._altitude_agl()
            reading = self.sensor_suite.sample(
                time_s=float(self.data.time),
                dt_s=dt_elapsed,
                pos_world_m=pos_true,
                vel_world_mps=lin_vel,
                quat_wxyz=self._canonical_quat(),
                ang_vel_body_radps=ang_vel_b_now,
                specific_force_body_mps2=avg_spec_force_b,
                alt_agl_m=alt_agl_now,
                dynamic_pressure_kpa=float(
                    self._last_physics.get("dynamic_pressure_pa", 0.0)
                )
                / 1000.0,
                fuel_frac=self._mass_props.propellant_fraction,
                com_z_m=float(self._mass_props.com_body_m[2]),
                gimbal_rad=self.propulsion.gimbal_rad,
                is_reset=False,
            )
            ekf_state = self.ekf.step(
                reading,
                dt_elapsed,
                gravity_world_mps2=last_g_world,
                expected_thrust_body_n=avg_thrust_b,
                mass_kg=self._mass_props.total_mass_kg,
                air_density_kgm3=last_air_density,
                pad_pos_world_m=self._pad_pose.position_m,
                pad_up_world=self._pad_pose.rot_pad_to_world[:, 2],
                ground_contact_active=(support_force > 0.0),
                side_area_m2=self.vehicle_spec.side_area_m2,
                frontal_area_m2=self.vehicle_spec.reference_area_m2,
            )
            self._last_ekf_state = ekf_state
            obs = self.ekf.to_observation(
                fuel_frac=reading.fuel_frac,
                com_z_m=reading.com_z_m,
                gimbal_rad=reading.gimbal_rad,
                dynamic_pressure_kpa=reading.dynamic_pressure_kpa,
                pad_pos_world_m=self._pad_pose.position_m,
                pad_up_world=self._pad_pose.rot_pad_to_world[:, 2],
            )
            self._last_physics.update(
                {
                    "ekf_pos_m": [float(v) for v in ekf_state.pos_world_m],
                    "ekf_pos_error_m": float(
                        np.linalg.norm(ekf_state.pos_world_m - pos_true)
                    ),
                    "ekf_vel_error_mps": float(
                        np.linalg.norm(ekf_state.vel_world_mps - lin_vel)
                    ),
                    "ekf_sigma_m": [float(v) for v in ekf_state.pos_sigma_m],
                    "ekf_wind_est_mps": [float(v) for v in ekf_state.wind_est_mps],
                    "gps_healthy": bool(reading.gps_healthy),
                    "imu_healthy": bool(reading.imu_healthy),
                }
            )
        else:
            obs = self._apply_sensor_model(clean_obs, reset=False)
            self._last_physics.update(
                {
                    "ekf_pos_m": [float(v) for v in self.data.qpos[:3]],
                    "ekf_pos_error_m": 0.0,
                    "ekf_vel_error_mps": 0.0,
                    "ekf_sigma_m": [0.0, 0.0, 0.0],
                    "ekf_wind_est_mps": list(self._last_physics["wind_world_mps"]),
                    "gps_healthy": True,
                    "imu_healthy": True,
                }
            )
        self._last_physics["sensor_obs"] = [float(v) for v in obs]

        self._done = outcome is not None
        info = {
            "outcome": outcome,
            "time": float(self.data.time),
            "settled_s": float(self._settled_s),
            "pad": self._pad_pose_dict(),
            "physics": dict(self._last_physics),
            "reward_components": {
                "dense": float(dense_reward),
                "terminal": float(terminal_reward),
            },
        }
        return (
            obs,
            reward,
            outcome in ("landed", "crashed", "out_of_bounds"),
            outcome == "timeout",
            info,
        )
