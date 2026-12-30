"""Realistic 3D MuJoCo rocket landing environment (`Apogee/RealisticRocketLanding-v1`)."""

from __future__ import annotations

import math
from importlib.resources import files
from typing import Any, ClassVar

import gymnasium as gym
import mujoco
import numpy as np
from apogee_aerodynamics import AerodynamicsModel, AtmosphereModel, WindModel
from apogee_material import VehicleSpec, build_vehicle_spec
from apogee_physics import (
    GravityModel,
    MassProperties,
    PropulsionModel,
    compute_mass_properties,
    sync_mujoco_mass_properties,
)
from gymnasium import spaces

_FOOT_GEOM_NAMES = ("foot_x_pos", "foot_x_neg", "foot_y_pos", "foot_y_neg")
_FOOT_RADIUS_M = 0.15
_PAD_RADIUS_M = 14.5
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
}
_SCENARIOS = ("train", "evaluation", "debug", "windy", "hover_slam")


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
    """Realistic 3D booster landing environment with live mass/CoM/inertia, wind, aero, and TVC.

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

        self.physics_dt_s = float(physics_dt_s)
        self.control_substeps = int(control_substeps)
        self.control_dt_s = self.physics_dt_s * self.control_substeps
        self.max_seconds = float(max_seconds)
        self._horizon_steps = max(1, round(self.max_seconds / self.physics_dt_s))
        self.bounds = tuple(map(float, bounds))

        # Default physics configuration (may be overridden per-episode in reset(options=...))
        self._default_planet = str(planet)
        self._default_gravity_override = gravity_mps2
        self._default_material_preset = str(material_preset)
        self._default_propellant_fraction = float(propellant_fraction)
        self._default_mean_wind = tuple(
            map(float, _finite_array(mean_wind_mps, "mean_wind_mps"))
        )
        self._default_turbulence = float(turbulence_intensity)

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
        self._foot_geom_ids = tuple(
            self.model.geom(name).id for name in _FOOT_GEOM_NAMES
        )

        # Instantiate physics subsystems
        self.vehicle_spec: VehicleSpec = build_vehicle_spec(
            self._default_material_preset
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
        self.propulsion = PropulsionModel(self.vehicle_spec)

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

        # Episode state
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
        min_foot_z = min(
            float(self.data.geom_xpos[gid][2]) - _FOOT_RADIUS_M
            for gid in self._foot_geom_ids
        )
        return max(0.0, min_foot_z)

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
        }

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
    ) -> dict[str, Any]:
        return {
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
        }

    def _obs(self) -> np.ndarray:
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

    def _shaping_potential(self) -> float:
        pos = self.data.qpos[:3]
        lin_vel, ang_vel = self._body_velocities_world()
        alt_agl = self._altitude_agl()
        r_xy = math.hypot(float(pos[0]), float(pos[1]))
        tilt = self._tilt_rad()

        # Glideslope target velocity: smooth approach toward pad center and gentle touchdown
        v_xy_target = np.clip(-0.35 * pos[:2], -8.0, 8.0)
        v_z_target = -min(12.0, 0.28 * alt_agl + 0.6)
        v_target = np.array([v_xy_target[0], v_xy_target[1], v_z_target])
        vel_err = float(np.linalg.norm(lin_vel - v_target))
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
        prop_frac = float(
            opts.get("propellant_fraction", self._default_propellant_fraction)
        )

        # Rebuild vehicle/environment models if preset or gravity changed
        if material_preset != self.vehicle_spec.material_preset:
            self.vehicle_spec = build_vehicle_spec(material_preset)
            self.aerodynamics = AerodynamicsModel(self.vehicle_spec)
            self.propulsion = PropulsionModel(self.vehicle_spec)

        self.atmosphere = AtmosphereModel(
            planet, gravity_override_mps2=gravity_override
        )
        self.gravity = GravityModel(planet, gravity_override_mps2=gravity_override)

        # Scenario defaults for initial state and wind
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
        else:  # "train"
            pos_default = ((-8.0, -8.0, 37.2), (8.0, 8.0, 52.2))
            vel_default = ((-3.0, -3.0, -10.0), (3.0, 3.0, -3.0))
            att_default = ((-0.12, -0.12, -0.2), (0.12, 0.12, 0.2))

        xy_lim, z_lo, z_hi = self.bounds
        pos_interval = _interval(
            opts.get("position", pos_default),
            "position",
            (-xy_lim, -xy_lim, z_lo),
            (xy_lim, xy_lim, z_hi),
        )
        vel_interval = _interval(
            opts.get("velocity", vel_default),
            "velocity",
            -500.0,
            500.0,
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

        self._done = True
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:3] = _sample(pos_interval)
        self.data.qvel[:3] = _sample(vel_interval)
        mujoco.mju_euler2Quat(
            self.data.qpos[3:7], np.ascontiguousarray(_sample(att_interval)), "xyz"
        )
        self.data.xfrc_applied[:] = 0.0

        # Initialize propulsion, mass properties, and MuJoCo inertial parameters
        alt_init = max(0.0, float(self.data.qpos[2]) + self.vehicle_spec.foot_z_m)
        atmo0 = self.atmosphere.sample(alt_init)
        self.propulsion.reset(
            propellant_fraction=prop_frac,
            initial_throttle=0.0,
            ambient_temp_k=atmo0.temperature_k,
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

        alt_agl = self._altitude_agl()
        self._update_leg_deploy(alt_agl)
        rot = self._rotation_matrix()
        lin_vel, ang_vel_w = self._body_velocities_world()
        ang_vel_b = rot.T @ ang_vel_w
        wind0 = self.wind.wind_at(alt_agl)
        aero0 = self.aerodynamics.compute(
            vel_world_mps=lin_vel,
            ang_vel_body_radps=ang_vel_b,
            rot_body_to_world=rot,
            wind_world_mps=wind0,
            atmo=atmo0,
            com_body_m=self._mass_props.com_body_m,
            leg_deploy=self._leg_deploy,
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
            nozzle_temp_k=self.propulsion.nozzle_temp_k,
            leg_deploy=self._leg_deploy,
            ground_contact_n=0.0,
        )
        self._prev_potential = self._shaping_potential()
        obs = self._obs()
        self._done = False
        return obs, {
            "outcome": None,
            "time": 0.0,
            "scenario": scenario,
            "vehicle": self.vehicle_spec.to_metadata(),
            "environment": self._environment_metadata(),
            "physics": dict(self._last_physics),
        }

    def _classify(self) -> tuple[str | None, float]:
        leg_pad = False
        support_force = 0.0
        for idx, contact in enumerate(self.data.contact[: self.data.ncon]):
            names = {self.model.geom(i).name for i in (contact.geom1, contact.geom2)}
            if "ground" in names or "rocket_body" in names or "rocket_nozzle" in names:
                force = np.zeros(6)
                mujoco.mj_contactForce(self.model, self.data, idx, force)
                return "crashed", max(0.0, float(force[0]))
            if "pad" in names and any(n.startswith("foot_") for n in names):
                if abs(float(contact.frame[2])) < 1.0 - 1e-4:
                    return "crashed", support_force
                leg_pad = True
                force = np.zeros(6)
                mujoco.mj_contactForce(self.model, self.data, idx, force)
                support_force += max(0.0, float(force[0]))

        if leg_pad:
            pos = self.data.qpos[:3]
            lin_vel, ang_vel = self._body_velocities_world()
            r_xy = math.hypot(float(pos[0]), float(pos[1]))
            v_xy = math.hypot(float(lin_vel[0]), float(lin_vel[1]))
            v_z = abs(float(lin_vel[2]))
            tilt = self._tilt_rad()
            ang_speed = float(np.linalg.norm(ang_vel))
            if (
                r_xy > _PAD_RADIUS_M
                or v_xy > self.max_horizontal_speed_m_s
                or v_z > self.max_vertical_speed_m_s
                or tilt > self.max_landing_tilt_rad
                or ang_speed > self.max_angular_speed_rad_s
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

        xy_lim, z_lo, z_hi = self.bounds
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

        for _ in range(self.control_substeps):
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

            # Conserve mass, CoM, and Moment of Inertia in MuJoCo before integrating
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

            aero_out = self.aerodynamics.compute(
                vel_world_mps=lin_vel,
                ang_vel_body_radps=ang_vel_b,
                rot_body_to_world=rot,
                wind_world_mps=wind_world,
                atmo=atmo,
                com_body_m=self._mass_props.com_body_m,
                leg_deploy=self._leg_deploy,
            )

            # Apply total force & torque (about live CoM xipos) in world coordinates
            total_force_world = prop_out.thrust_vector_world_n + aero_out.force_world_n
            total_torque_body = prop_out.total_torque_body_nm + aero_out.torque_body_nm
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
                nozzle_temp_k=prop_out.nozzle_temp_k,
                leg_deploy=self._leg_deploy,
                ground_contact_n=support_force,
            )
            if outcome is not None:
                break

        dt_elapsed = max(1e-6, float(self.data.time) - start_time)
        potential = self._shaping_potential()
        shaping_delta = potential - self._prev_potential
        self._prev_potential = potential

        tilt = self._tilt_rad()
        lin_vel, ang_vel = self._body_velocities_world()
        pos = self.data.qpos[:3]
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
            r_xy = math.hypot(float(pos[0]), float(pos[1]))
            vz = abs(float(lin_vel[2]))
            terminal_reward = (
                150.0
                + 30.0 * math.exp(-r_xy / 3.0)
                + 20.0 * math.exp(-vz / 1.0)
                + 20.0 * self._mass_props.propellant_fraction
            )
        elif outcome == "crashed":
            impact_speed = float(np.linalg.norm(lin_vel))
            terminal_reward = -100.0 - min(80.0, 3.0 * impact_speed)
        elif outcome == "out_of_bounds":
            terminal_reward = -100.0
        elif outcome == "timeout":
            terminal_reward = -40.0

        reward = float(dense_reward + terminal_reward)
        obs = self._obs()
        self._done = outcome is not None
        info = {
            "outcome": outcome,
            "time": float(self.data.time),
            "settled_s": float(self._settled_s),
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
