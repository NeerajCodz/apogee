"""Falcon-Heavy synchronized dual side-booster landing environment (`Apogee/DualBoosterLanding-v1`).

Simulates TWO independent 6-DOF reusable boosters simultaneously descending onto
`LZ-1 = (-14.0, 0.0, 0.0)` and `LZ-2 = (+14.0, 0.0, 0.0)` inside one shared MuJoCo
world with:
  - Shared 3D turbulent wind field across the landing complex
  - Inverse-square inter-booster exhaust plume cross-wash coupling at low altitude
  - Live inter-booster separation safety monitoring and collision detection
  - Synchronized twin-booster GNC coordinator (`DualBoosterCoordinator`)
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, ClassVar

import gymnasium as gym
import mujoco
import numpy as np
from apogee_aerodynamics import (
    AerodynamicsModel,
    AtmosphereModel,
    WindModel,
    get_planet,
)
from apogee_material import (
    HULL_MATERIAL_PRESETS,
    VehicleSpec,
    build_vehicle_spec,
    get_engine_cluster_preset,
)
from apogee_physics import (
    GravityModel,
    MassProperties,
    PropellantSloshModel,
    PropulsionModel,
    ThermalAndLoadModel,
    compute_mass_properties,
    sync_mujoco_mass_properties,
)
from gymnasium import spaces

LZ1_POS_M: tuple[float, float, float] = (-14.0, 0.0, 0.0)
LZ2_POS_M: tuple[float, float, float] = (14.0, 0.0, 0.0)
PAD_RADIUS_M: float = 9.5
MIN_SAFE_SEPARATION_M: float = 6.0
COLLISION_SEPARATION_M: float = 2.2
OBS_DIM: int = 46
ACTION_DIM: int = 8

_FOOT_SUFFIXES: tuple[str, ...] = (
    "foot_x_pos",
    "foot_x_neg",
    "foot_y_pos",
    "foot_y_neg",
)

_DUAL_BOOSTER_XML = """
<mujoco model="apogee_dual_booster_landing">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.005" gravity="0 0 -9.80665" integrator="implicitfast"/>
  <default>
    <geom friction="1.15 0.015 0.001" condim="3"/>
    <default class="landing_foot">
      <geom friction="1.25 0.02 0.002" solref="0.04 1.0" solimp="0.9 0.96 0.005"/>
    </default>
  </default>
  <worldbody>
    <geom name="ground" type="plane" pos="0 0 -0.10" size="300 300 0.1" rgba="0.22 0.24 0.26 1"/>
    <geom name="pad_a" type="cylinder" pos="-14 0 -0.05" size="10.0 0.05" rgba="0.46 0.47 0.49 1"/>
    <geom name="pad_b" type="cylinder" pos="14 0 -0.05" size="10.0 0.05" rgba="0.46 0.47 0.49 1"/>

    <body name="booster_a" pos="-14 0 55">
      <freejoint name="booster_a_free"/>
      <inertial pos="0 0 -0.95" mass="3430.0" diaginertia="48500.0 48500.0 1180.0"/>
      <geom name="a_body" type="cylinder" pos="0 0 0" size="0.60 6.0" rgba="0.86 0.88 0.90 1"/>
      <geom name="a_nozzle" type="cylinder" pos="0 0 -6.30" size="0.34 0.45" rgba="0.25 0.24 0.26 1"/>
      <geom name="a_foot_x_pos" class="landing_foot" type="sphere" pos="2.40 0 -7.05" size="0.15"/>
      <geom name="a_foot_x_neg" class="landing_foot" type="sphere" pos="-2.40 0 -7.05" size="0.15"/>
      <geom name="a_foot_y_pos" class="landing_foot" type="sphere" pos="0 2.40 -7.05" size="0.15"/>
      <geom name="a_foot_y_neg" class="landing_foot" type="sphere" pos="0 -2.40 -7.05" size="0.15"/>
    </body>

    <body name="booster_b" pos="14 0 55">
      <freejoint name="booster_b_free"/>
      <inertial pos="0 0 -0.95" mass="3430.0" diaginertia="48500.0 48500.0 1180.0"/>
      <geom name="b_body" type="cylinder" pos="0 0 0" size="0.60 6.0" rgba="0.86 0.88 0.90 1"/>
      <geom name="b_nozzle" type="cylinder" pos="0 0 -6.30" size="0.34 0.45" rgba="0.25 0.24 0.26 1"/>
      <geom name="b_foot_x_pos" class="landing_foot" type="sphere" pos="2.40 0 -7.05" size="0.15"/>
      <geom name="b_foot_x_neg" class="landing_foot" type="sphere" pos="-2.40 0 -7.05" size="0.15"/>
      <geom name="b_foot_y_pos" class="landing_foot" type="sphere" pos="0 2.40 -7.05" size="0.15"/>
      <geom name="b_foot_y_neg" class="landing_foot" type="sphere" pos="0 -2.40 -7.05" size="0.15"/>
    </body>
  </worldbody>
</mujoco>
"""


def compute_plume_crosswash_force(
    source_pos_m: np.ndarray,
    target_pos_m: np.ndarray,
    source_thrust_n: float,
    *,
    foot_z_m: float = -7.2,
    target_side_area_m2: float = 14.4,
    wash_scale_m: float = 12.0,
    gain: float = 2.4,
    min_dist_m: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute inverse-square exhaust plume ground-wash disturbance force & torque on `target`.

    When `source` fires thrust `T` at low altitude above the pad, its supersonic plume
    impinges on the concrete surface and spreads radially outward as a wall jet, pushing
    the neighboring `target` booster laterally away with inverse-square radial attenuation
    and exponential altitude decay:

        F_mag = gain * (T * A_side) / (2 * pi * (d_xy^2 + d_0^2))
                * exp(-h_src / h_wash) * exp(-h_tgt / h_wash)

    Returns `(force_world_n, torque_world_nm)`.
    """
    thrust = float(source_thrust_n)
    if thrust <= 0.0 or not math.isfinite(thrust):
        zero = np.zeros(3, dtype=np.float64)
        return zero, zero.copy()

    src = np.asarray(source_pos_m, dtype=np.float64)
    tgt = np.asarray(target_pos_m, dtype=np.float64)
    delta_xy = np.array([tgt[0] - src[0], tgt[1] - src[1], 0.0], dtype=np.float64)
    d_xy = float(np.linalg.norm(delta_xy))
    if d_xy <= 1e-6:
        zero = np.zeros(3, dtype=np.float64)
        return zero, zero.copy()

    h_src = max(0.0, float(src[2]) + float(foot_z_m))
    h_tgt = max(0.0, float(tgt[2]) + float(foot_z_m))
    alt_factor = math.exp(-h_src / max(1.0, wash_scale_m)) * math.exp(
        -h_tgt / max(1.0, wash_scale_m)
    )
    if alt_factor < 1e-5:
        zero = np.zeros(3, dtype=np.float64)
        return zero, zero.copy()

    radial_denom = 2.0 * math.pi * (d_xy * d_xy + min_dist_m * min_dist_m)
    f_mag = gain * (thrust * target_side_area_m2 / radial_denom) * alt_factor
    r_hat = delta_xy / d_xy
    force_world = f_mag * r_hat
    # Ground-wash wall jet strikes the lower fuselage (~3.2 m below CoM), inducing a mild tilt torque
    torque_world = np.cross(np.array([0.0, 0.0, -3.2], dtype=np.float64), force_world)
    return force_world, torque_world


def _quat_to_rotmat(quat_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(quat_wxyz, dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = q / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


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
class DualBoosterConfig:
    """Configuration for a synchronized dual side-booster landing mission."""

    planet: str = "earth"
    material_preset: str = "al_li_2195"
    engine_cluster: str | int = "1_engine"
    wind_speed_mps: float = 4.0
    turbulence_intensity: float = 0.8
    propellant_fraction: float = 0.75
    enable_crosswash: bool = True
    seed: int = 42

    def __post_init__(self) -> None:
        planet = get_planet(str(self.planet).strip().lower()).key
        material = str(self.material_preset).strip().lower()
        if material not in HULL_MATERIAL_PRESETS:
            raise ValueError(
                f"material_preset must be one of {HULL_MATERIAL_PRESETS}, got {self.material_preset!r}"
            )
        cluster = get_engine_cluster_preset(self.engine_cluster).key
        wind_s = float(self.wind_speed_mps)
        turb = float(self.turbulence_intensity)
        prop_f = float(self.propellant_fraction)
        if not math.isfinite(wind_s) or wind_s < 0.0:
            raise ValueError("wind_speed_mps must be finite and nonnegative")
        if not math.isfinite(turb) or turb < 0.0:
            raise ValueError("turbulence_intensity must be finite and nonnegative")
        if not (0.05 <= prop_f <= 1.0):
            raise ValueError("propellant_fraction must lie in [0.05, 1.0]")

        object.__setattr__(self, "planet", planet)
        object.__setattr__(self, "material_preset", material)
        object.__setattr__(self, "engine_cluster", cluster)
        object.__setattr__(self, "wind_speed_mps", wind_s)
        object.__setattr__(self, "turbulence_intensity", turb)
        object.__setattr__(self, "propellant_fraction", prop_f)
        object.__setattr__(self, "enable_crosswash", bool(self.enable_crosswash))
        object.__setattr__(self, "seed", int(self.seed))

    @classmethod
    def from_mapping(
        cls, config: DualBoosterConfig | dict[str, Any] | None
    ) -> DualBoosterConfig:
        if config is None:
            return cls()
        if isinstance(config, cls):
            return config
        if not isinstance(config, dict):
            raise TypeError("config must be DualBoosterConfig, dict, or None")
        valid = {
            "planet",
            "material_preset",
            "engine_cluster",
            "wind_speed_mps",
            "turbulence_intensity",
            "propellant_fraction",
            "enable_crosswash",
            "seed",
        }
        filtered = {k: v for k, v in config.items() if k in valid and v is not None}
        return cls(**filtered)


class _BoosterRuntime:
    """Per-booster physics subsystems and landing state inside DualBoosterEnv."""

    def __init__(
        self,
        *,
        name: str,
        prefix: str,
        pad_name: str,
        pad_pos_m: tuple[float, float, float],
        body_id: int,
        qpos_adr: int,
        qvel_adr: int,
        spec: VehicleSpec,
        engine_cluster: str,
    ) -> None:
        self.name = name
        self.prefix = prefix
        self.pad_name = pad_name
        self.pad_pos_m = np.array(pad_pos_m, dtype=np.float64)
        self.body_id = int(body_id)
        self.qpos_adr = int(qpos_adr)
        self.qvel_adr = int(qvel_adr)
        self.body_geom_name = f"{prefix}_body"
        self.nozzle_geom_name = f"{prefix}_nozzle"
        self.foot_geom_names = frozenset(f"{prefix}_{s}" for s in _FOOT_SUFFIXES)

        self.aerodynamics = AerodynamicsModel(spec)
        self.propulsion = PropulsionModel(spec, engine_cluster=engine_cluster)
        self.slosh = PropellantSloshModel(spec)
        self.thermal = ThermalAndLoadModel(spec)

        self.mass_props: MassProperties = compute_mass_properties(
            spec,
            spec.lox_tank.max_propellant_kg * 0.75,
            spec.rp1_tank.max_propellant_kg * 0.75,
        )
        self.prev_ang_vel_body = np.zeros(3, dtype=np.float64)
        self.leg_deploy = 0.0
        self.last_ground_contact_n = 0.0
        self.last_thrust_n = 0.0
        self.last_crosswash_world_n = np.zeros(3, dtype=np.float64)
        self.settled_s = 0.0
        self.outcome: str | None = None
        self.touchdown_time_s: float | None = None
        self.last_physics: dict[str, Any] = {}


class DualBoosterEnv(gym.Env):
    """Falcon-Heavy synchronized dual side-booster MuJoCo environment (`Apogee/DualBoosterLanding-v1`).

    Action space: `Box(-1, 1, (8,), float32)` (`action[:4]` Booster A, `action[4:8]` Booster B).
    Observation space: `Box((46,), float32)` (`obs_a(22) + obs_b(22) + [separation_m, crosswash_peak_n]`).
    """

    metadata: ClassVar[dict[str, Any]] = {"render_modes": []}

    def __init__(
        self,
        *,
        planet: str = "earth",
        material_preset: str = "al_li_2195",
        engine_cluster: str | int = "1_engine",
        propellant_fraction: float = 0.75,
        mean_wind_mps: tuple[float, float, float] = (3.5, -1.5, 0.0),
        turbulence_intensity: float = 0.8,
        enable_crosswash: bool = True,
        enable_slosh: bool = True,
        max_seconds: float = 40.0,
        physics_dt_s: float = 0.005,
        control_substeps: int = 4,
        render_mode: str | None = None,
    ) -> None:
        if render_mode is not None:
            raise ValueError("DualBoosterEnv has no render modes")
        self.physics_dt_s = float(physics_dt_s)
        self.control_substeps = int(control_substeps)
        self.control_dt_s = self.physics_dt_s * self.control_substeps
        self.max_seconds = float(max_seconds)
        self._horizon_steps = max(1, round(self.max_seconds / self.physics_dt_s))
        self.bounds = (130.0, -4.0, 240.0)

        self._default_planet = str(planet)
        self._default_material_preset = str(material_preset)
        self._default_engine_cluster = get_engine_cluster_preset(engine_cluster).key
        self._default_propellant_fraction = float(propellant_fraction)
        self._default_mean_wind = tuple(float(v) for v in mean_wind_mps)
        self._default_turbulence = float(turbulence_intensity)
        self.enable_crosswash = bool(enable_crosswash)
        self._enable_slosh = bool(enable_slosh)

        self.model = mujoco.MjModel.from_xml_string(_DUAL_BOOSTER_XML)
        self.model.opt.timestep = self.physics_dt_s
        self.data = mujoco.MjData(self.model)
        self._const_data = mujoco.MjData(self.model)

        self.vehicle_spec: VehicleSpec = build_vehicle_spec(
            self._default_material_preset, engine_cluster=self._default_engine_cluster
        )
        self.atmosphere = AtmosphereModel(self._default_planet)
        self.gravity = GravityModel(self._default_planet)
        self.wind = WindModel(
            self._default_mean_wind, turbulence_intensity=self._default_turbulence
        )

        self.boosters = self._create_boosters(
            self.vehicle_spec, self._default_engine_cluster
        )

        # Landing criteria
        self.max_vertical_speed_m_s = 3.0
        self.max_horizontal_speed_m_s = 1.6
        self.max_landing_tilt_rad = math.radians(12.0)
        self.max_angular_speed_rad_s = 0.65
        self.stable_contact_s = 0.6

        self.action_space = spaces.Box(-1.0, 1.0, (ACTION_DIM,), dtype=np.float32)
        limit = float(np.finfo(np.float32).max)
        low = np.full(OBS_DIM, -limit, dtype=np.float32)
        high = np.full(OBS_DIM, limit, dtype=np.float32)
        for base in (0, 22):
            low[base + 6 : base + 10] = -1.0
            high[base + 6 : base + 10] = 1.0
            low[base + 13] = 0.0
            high[base + 13] = 1.0
            low[base + 20] = 0.0
        low[44] = 0.0
        low[45] = 0.0
        self.observation_space = spaces.Box(low, high, dtype=np.float32)

        self._steps = 0
        self._done = True
        self._min_separation_m = 28.0
        self._peak_crosswash_n = 0.0

    def _create_boosters(
        self, spec: VehicleSpec, cluster_key: str
    ) -> tuple[_BoosterRuntime, _BoosterRuntime]:
        j_a = self.model.joint("booster_a_free").id
        j_b = self.model.joint("booster_b_free").id
        b_a = _BoosterRuntime(
            name="booster_a",
            prefix="a",
            pad_name="pad_a",
            pad_pos_m=LZ1_POS_M,
            body_id=self.model.body("booster_a").id,
            qpos_adr=int(self.model.jnt_qposadr[j_a]),
            qvel_adr=int(self.model.jnt_dofadr[j_a]),
            spec=spec,
            engine_cluster=cluster_key,
        )
        b_b = _BoosterRuntime(
            name="booster_b",
            prefix="b",
            pad_name="pad_b",
            pad_pos_m=LZ2_POS_M,
            body_id=self.model.body("booster_b").id,
            qpos_adr=int(self.model.jnt_qposadr[j_b]),
            qvel_adr=int(self.model.jnt_dofadr[j_b]),
            spec=spec,
            engine_cluster=cluster_key,
        )
        return (b_a, b_b)

    def _pos(self, b: _BoosterRuntime) -> np.ndarray:
        return self.data.qpos[b.qpos_adr : b.qpos_adr + 3].copy()

    def _quat(self, b: _BoosterRuntime) -> np.ndarray:
        q = self.data.qpos[b.qpos_adr + 3 : b.qpos_adr + 7].copy()
        n = float(np.linalg.norm(q))
        if n > 0.0:
            q /= n
        if q[0] < 0.0:
            q = -q
        return q

    def _rot(self, b: _BoosterRuntime) -> np.ndarray:
        return self.data.xmat[b.body_id].reshape(3, 3).copy()

    def _velocities_world(self, b: _BoosterRuntime) -> tuple[np.ndarray, np.ndarray]:
        vel6 = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(
            self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, b.body_id, vel6, 0
        )
        return vel6[3:6].copy(), vel6[0:3].copy()

    def _alt_agl(self, b: _BoosterRuntime) -> float:
        return max(0.0, float(self._pos(b)[2]) + self.vehicle_spec.foot_z_m)

    def _booster_obs(self, b: _BoosterRuntime) -> np.ndarray:
        pos = self._pos(b)
        lin_vel, ang_vel = self._velocities_world(b)
        quat = self._quat(b)
        alt_agl = self._alt_agl(b)
        wind = self.wind.wind_at(alt_agl)
        q_kpa = float(b.last_physics.get("dynamic_pressure_pa", 0.0)) / 1000.0
        return np.array(
            [
                pos[0],
                pos[1],
                pos[2],
                lin_vel[0],
                lin_vel[1],
                lin_vel[2],
                quat[0],
                quat[1],
                quat[2],
                quat[3],
                ang_vel[0],
                ang_vel[1],
                ang_vel[2],
                b.mass_props.propellant_fraction,
                float(b.mass_props.com_body_m[2]),
                wind[0],
                wind[1],
                wind[2],
                float(b.propulsion.gimbal_rad[0]),
                float(b.propulsion.gimbal_rad[1]),
                q_kpa,
                alt_agl,
            ],
            dtype=np.float32,
        )

    def _separation_m(self) -> float:
        return float(
            np.linalg.norm(self._pos(self.boosters[0]) - self._pos(self.boosters[1]))
        )

    def _full_obs(self) -> np.ndarray:
        obs_a = self._booster_obs(self.boosters[0])
        obs_b = self._booster_obs(self.boosters[1])
        sep = self._separation_m()
        cw_peak = max(
            float(np.linalg.norm(self.boosters[0].last_crosswash_world_n)),
            float(np.linalg.norm(self.boosters[1].last_crosswash_world_n)),
        )
        return np.concatenate(
            [obs_a, obs_b, np.array([sep, cw_peak], dtype=np.float32)]
        )

    def _build_physics_dict(
        self,
        b: _BoosterRuntime,
        *,
        thrust_n: float,
        thrust_world: np.ndarray,
        gimbal_rad: np.ndarray,
        rcs_torque_body: np.ndarray,
        wind_world: np.ndarray,
        drag_world: np.ndarray,
        gravity_world: np.ndarray,
        cop_body: np.ndarray,
        q_pa: float,
        rho_kgm3: float,
        mach: float,
        nozzle_temp_k: float,
        ground_contact_n: float,
        thermal_out: Any,
        slosh_xy: np.ndarray,
        slosh_force_b: np.ndarray,
    ) -> dict[str, Any]:
        return {
            "mass_kg": float(b.mass_props.total_mass_kg),
            "propellant_kg": float(b.mass_props.propellant_mass_kg),
            "propellant_fraction": float(b.mass_props.propellant_fraction),
            "lox_fraction": float(b.mass_props.lox_fraction),
            "fuel_fraction": float(b.mass_props.rp1_fraction),
            "com_body_m": [float(v) for v in b.mass_props.com_body_m],
            "cop_body_m": [float(v) for v in cop_body],
            "inertia_diag_kgm2": [float(v) for v in b.mass_props.inertia_diag_kgm2],
            "thrust_n": float(max(0.0, thrust_n)),
            "thrust_vector_world_n": [float(v) for v in thrust_world],
            "gimbal_rad": [float(gimbal_rad[0]), float(gimbal_rad[1])],
            "rcs_torque_body_nm": [float(v) for v in rcs_torque_body],
            "wind_world_mps": [float(v) for v in wind_world],
            "drag_world_n": [float(v) for v in drag_world],
            "gravity_world_mps2": [float(v) for v in gravity_world],
            "dynamic_pressure_pa": float(max(0.0, q_pa)),
            "air_density_kgm3": float(max(0.0, rho_kgm3)),
            "mach": float(max(0.0, mach)),
            "nozzle_temp_k": float(max(120.0, nozzle_temp_k)),
            "leg_deploy": float(np.clip(b.leg_deploy, 0.0, 1.0)),
            "ground_contact_n": float(max(0.0, ground_contact_n)),
            "slosh_xy_m": [float(slosh_xy[0]), float(slosh_xy[1])],
            "slosh_force_body_n": [float(v) for v in slosh_force_b],
            "engine_health": [bool(h) for h in b.propulsion.engine_health],
            "engine_throttles": [float(t) for t in b.propulsion.engine_throttles],
            "chamber_pressure_pa": float(b.propulsion.chamber_pressure_pa),
            "exit_pressure_pa": float(b.propulsion.exit_pressure_pa),
            "pressure_ratio": float(b.propulsion.pressure_ratio),
            "g_load": float(thermal_out.g_load),
            "axial_g": float(thermal_out.axial_g),
            "lateral_g": float(thermal_out.lateral_g),
            "stress_ratio": float(thermal_out.stress_ratio),
            "hull_temp_k": float(thermal_out.hull_temp_k),
            "aero_heat_flux_w_m2": float(thermal_out.aero_heat_flux_w_m2),
            "leg_stroke_m": float(thermal_out.leg_stroke_m),
            "pad_pos_m": [float(v) for v in b.pad_pos_m],
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        opts = {} if options is None else dict(options)

        planet = str(opts.get("planet", self._default_planet))
        material_preset = str(
            opts.get("material_preset", self._default_material_preset)
        )
        cluster_key = get_engine_cluster_preset(
            opts.get("engine_cluster", self._default_engine_cluster)
        ).key
        prop_frac = float(
            opts.get("propellant_fraction", self._default_propellant_fraction)
        )
        self.enable_crosswash = bool(
            opts.get("enable_crosswash", self.enable_crosswash)
        )

        if (
            material_preset != self.vehicle_spec.material_preset
            or cluster_key != self.vehicle_spec.engine_cluster
        ):
            self.vehicle_spec = build_vehicle_spec(
                material_preset, engine_cluster=cluster_key
            )
            self.boosters = self._create_boosters(self.vehicle_spec, cluster_key)

        self.atmosphere = AtmosphereModel(planet)
        self.gravity = GravityModel(planet)

        mean_wind = opts.get("mean_wind_mps", self._default_mean_wind)
        turb = float(opts.get("turbulence_intensity", self._default_turbulence))
        wind_seed = int(self.np_random.integers(0, 2**31 - 1))
        self.wind.reset(
            seed=wind_seed,
            mean_wind_world_mps=mean_wind,
            turbulence_intensity=turb,
        )

        # Sample slightly asymmetric twin-booster descent initial states over LZ-1 and LZ-2
        base_z = float(self.np_random.uniform(52.0, 62.0))
        dz_asym = float(self.np_random.uniform(-2.0, 2.0))
        pos_a0 = np.asarray(
            opts.get(
                "position_a",
                (
                    LZ1_POS_M[0] + float(self.np_random.uniform(-4.5, 3.0)),
                    float(self.np_random.uniform(-4.0, 4.0)),
                    base_z,
                ),
            ),
            dtype=np.float64,
        )
        pos_b0 = np.asarray(
            opts.get(
                "position_b",
                (
                    LZ2_POS_M[0] + float(self.np_random.uniform(-3.0, 4.5)),
                    float(self.np_random.uniform(-4.0, 4.0)),
                    base_z + dz_asym,
                ),
            ),
            dtype=np.float64,
        )
        vel_a0 = np.asarray(
            opts.get(
                "velocity_a",
                (
                    float(self.np_random.uniform(-2.0, 2.0)),
                    float(self.np_random.uniform(-1.8, 1.8)),
                    float(self.np_random.uniform(-10.5, -6.5)),
                ),
            ),
            dtype=np.float64,
        )
        vel_b0 = np.asarray(
            opts.get(
                "velocity_b",
                (
                    float(self.np_random.uniform(-2.0, 2.0)),
                    float(self.np_random.uniform(-1.8, 1.8)),
                    float(self.np_random.uniform(-10.5, -6.5)),
                ),
            ),
            dtype=np.float64,
        )
        att_a0 = np.asarray(
            opts.get(
                "attitude_a",
                (
                    float(self.np_random.uniform(-0.08, 0.08)),
                    float(self.np_random.uniform(-0.08, 0.08)),
                    float(self.np_random.uniform(-0.12, 0.12)),
                ),
            ),
            dtype=np.float64,
        )
        att_b0 = np.asarray(
            opts.get(
                "attitude_b",
                (
                    float(self.np_random.uniform(-0.08, 0.08)),
                    float(self.np_random.uniform(-0.08, 0.08)),
                    float(self.np_random.uniform(-0.12, 0.12)),
                ),
            ),
            dtype=np.float64,
        )

        mujoco.mj_resetData(self.model, self.data)
        self.data.xfrc_applied[:] = 0.0
        for b, p0, v0, a0 in (
            (self.boosters[0], pos_a0, vel_a0, att_a0),
            (self.boosters[1], pos_b0, vel_b0, att_b0),
        ):
            self.data.qpos[b.qpos_adr : b.qpos_adr + 3] = p0
            self.data.qvel[b.qvel_adr : b.qvel_adr + 3] = v0
            q_tmp = np.zeros(4, dtype=np.float64)
            mujoco.mju_euler2Quat(q_tmp, np.ascontiguousarray(a0), "xyz")
            self.data.qpos[b.qpos_adr + 3 : b.qpos_adr + 7] = q_tmp

            alt0 = max(0.0, float(p0[2]) + self.vehicle_spec.foot_z_m)
            atmo0 = self.atmosphere.sample(alt0)
            b.propulsion.reset(
                propellant_fraction=prop_frac,
                initial_throttle=0.0,
                ambient_temp_k=atmo0.temperature_k,
            )
            b.slosh.reset()
            b.thermal.reset(ambient_temp_k=atmo0.temperature_k)
            b.mass_props = compute_mass_properties(
                self.vehicle_spec, b.propulsion.lox_kg, b.propulsion.rp1_kg
            )
            sync_mujoco_mass_properties(
                self.model,
                self.data,
                b.body_id,
                b.mass_props,
                scratch_data=self._const_data,
            )
            b.leg_deploy = float(np.clip((18.0 - alt0) / 10.0, 0.0, 1.0))
            b.last_ground_contact_n = 0.0
            b.last_thrust_n = 0.0
            b.last_crosswash_world_n = np.zeros(3, dtype=np.float64)
            b.settled_s = 0.0
            b.outcome = None
            b.touchdown_time_s = None

        self.model.opt.gravity[:] = self.gravity.vector_world_at(base_z)
        mujoco.mj_forward(self.model, self.data)

        for b in self.boosters:
            alt0 = self._alt_agl(b)
            atmo0 = self.atmosphere.sample(alt0)
            rot = self._rot(b)
            lin_vel, ang_vel_w = self._velocities_world(b)
            ang_vel_b = rot.T @ ang_vel_w
            b.prev_ang_vel_body = ang_vel_b.copy()
            wind0 = self.wind.wind_at(alt0)
            aero0 = b.aerodynamics.compute(
                vel_world_mps=lin_vel,
                ang_vel_body_radps=ang_vel_b,
                rot_body_to_world=rot,
                wind_world_mps=wind0,
                atmo=atmo0,
                com_body_m=b.mass_props.com_body_m,
                leg_deploy=b.leg_deploy,
                sutton_graves_k=self.atmosphere.planet.sutton_graves_k,
            )
            th0 = b.thermal.step(
                dt_s=0.0,
                air_density_kgm3=atmo0.density_kgm3,
                airspeed_mps=float(np.linalg.norm(aero0.relative_vel_world_mps)),
                ambient_temp_k=atmo0.temperature_k,
                throttle=0.0,
                total_mass_kg=b.mass_props.total_mass_kg,
                thrust_body_n=np.zeros(3),
                aero_force_body_n=aero0.force_body_n,
                bending_torque_body_nm=aero0.torque_body_nm,
                ground_contact_n=0.0,
                leg_deploy=b.leg_deploy,
                sutton_graves_k=self.atmosphere.planet.sutton_graves_k,
            )
            b.last_physics = self._build_physics_dict(
                b,
                thrust_n=0.0,
                thrust_world=np.zeros(3),
                gimbal_rad=b.propulsion.gimbal_rad,
                rcs_torque_body=np.zeros(3),
                wind_world=wind0,
                drag_world=aero0.force_world_n,
                gravity_world=self.gravity.vector_world_at(alt0),
                cop_body=aero0.cop_body_m,
                q_pa=aero0.dynamic_pressure_pa,
                rho_kgm3=atmo0.density_kgm3,
                mach=aero0.mach,
                nozzle_temp_k=th0.nozzle_temp_k,
                ground_contact_n=0.0,
                thermal_out=th0,
                slosh_xy=np.zeros(2),
                slosh_force_b=np.zeros(3),
            )

        self._steps = 0
        self._done = False
        self._min_separation_m = self._separation_m()
        self._peak_crosswash_n = 0.0

        return self._full_obs(), self._build_info()

    def _classify_booster(self, b: _BoosterRuntime, sep_m: float) -> float:
        """Update booster landing/crash status and return vertical ground support force."""
        support_force = 0.0
        leg_pad = False

        for idx, contact in enumerate(self.data.contact[: self.data.ncon]):
            n1 = self.model.geom(contact.geom1).name
            n2 = self.model.geom(contact.geom2).name
            names = {n1, n2}
            # Check if this contact belongs to booster `b`
            is_body = b.body_geom_name in names or b.nozzle_geom_name in names
            is_foot = bool(names & b.foot_geom_names)
            if not (is_body or is_foot):
                continue
            if is_body or "ground" in names:
                f6 = np.zeros(6)
                mujoco.mj_contactForce(self.model, self.data, idx, f6)
                if b.outcome is None:
                    b.outcome = "crashed"
                return max(0.0, float(f6[0]))
            if b.pad_name in names and is_foot:
                leg_pad = True
                f6 = np.zeros(6)
                mujoco.mj_contactForce(self.model, self.data, idx, f6)
                support_force += max(0.0, float(f6[0]))

        if b.outcome is not None:
            return support_force

        if sep_m < COLLISION_SEPARATION_M:
            b.outcome = "crashed"
            return support_force

        pos = self._pos(b)
        lin_vel, ang_vel = self._velocities_world(b)
        rot = self._rot(b)
        if leg_pad:
            r_xy = math.hypot(
                float(pos[0] - b.pad_pos_m[0]), float(pos[1] - b.pad_pos_m[1])
            )
            v_xy = math.hypot(float(lin_vel[0]), float(lin_vel[1]))
            v_z = abs(float(lin_vel[2]))
            tilt = math.acos(float(np.clip(rot[2, 2], -1.0, 1.0)))
            ang_speed = float(np.linalg.norm(ang_vel))
            if (
                r_xy > PAD_RADIUS_M
                or v_xy > self.max_horizontal_speed_m_s
                or v_z > self.max_vertical_speed_m_s
                or tilt > self.max_landing_tilt_rad
                or ang_speed > self.max_angular_speed_rad_s
            ):
                b.outcome = "crashed"
                return support_force

        min_support = 0.15 * b.mass_props.total_mass_kg * self.gravity.magnitude_at(0.0)
        if leg_pad and support_force >= min_support:
            if b.touchdown_time_s is None:
                b.touchdown_time_s = float(self.data.time)
            b.settled_s += self.physics_dt_s
        else:
            b.settled_s = 0.0

        if b.settled_s >= self.stable_contact_s - 1e-9:
            b.outcome = "landed"
            return support_force

        xy_lim, z_lo, z_hi = self.bounds
        if abs(pos[0]) > xy_lim or abs(pos[1]) > xy_lim or not (z_lo <= pos[2] <= z_hi):
            b.outcome = "out_of_bounds"
        return support_force

    def _build_info(self) -> dict[str, Any]:
        b_a, b_b = self.boosters
        sep = self._separation_m()
        return {
            "time": float(self.data.time),
            "outcome_a": b_a.outcome,
            "outcome_b": b_b.outcome,
            "separation_m": float(sep),
            "min_separation_m": float(self._min_separation_m),
            "crosswash_a_world_n": [float(v) for v in b_a.last_crosswash_world_n],
            "crosswash_b_world_n": [float(v) for v in b_b.last_crosswash_world_n],
            "crosswash_a_n": float(np.linalg.norm(b_a.last_crosswash_world_n)),
            "crosswash_b_n": float(np.linalg.norm(b_b.last_crosswash_world_n)),
            "peak_crosswash_n": float(self._peak_crosswash_n),
            "physics_a": dict(b_a.last_physics),
            "physics_b": dict(b_b.last_physics),
            "touchdown_time_a_s": b_a.touchdown_time_s,
            "touchdown_time_b_s": b_b.touchdown_time_s,
        }

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._done:
            raise RuntimeError("reset is required before stepping DualBoosterEnv")
        act = np.asarray(action, dtype=np.float64)
        if (
            act.shape != (ACTION_DIM,)
            or not np.isfinite(act).all()
            or np.any(np.abs(act) > 1.0)
        ):
            raise ValueError("action must be 8 finite values in [-1, 1]")

        acts = (act[0:4], act[4:8])
        b_a, b_b = self.boosters

        for _ in range(self.control_substeps):
            self.wind.step(self.physics_dt_s)
            avg_alt = 0.5 * (self._alt_agl(b_a) + self._alt_agl(b_b))
            g_world = self.gravity.vector_world_at(avg_alt)
            self.model.opt.gravity[:] = g_world

            # Precompute inter-booster exhaust plume cross-wash from active engine thrusts
            pos_a = self._pos(b_a)
            pos_b = self._pos(b_b)
            if self.enable_crosswash:
                cw_a_f, cw_a_t = compute_plume_crosswash_force(
                    pos_b,
                    pos_a,
                    b_b.last_thrust_n,
                    foot_z_m=self.vehicle_spec.foot_z_m,
                    target_side_area_m2=self.vehicle_spec.side_area_m2,
                )
                cw_b_f, cw_b_t = compute_plume_crosswash_force(
                    pos_a,
                    pos_b,
                    b_a.last_thrust_n,
                    foot_z_m=self.vehicle_spec.foot_z_m,
                    target_side_area_m2=self.vehicle_spec.side_area_m2,
                )
            else:
                cw_a_f = cw_a_t = np.zeros(3, dtype=np.float64)
                cw_b_f = cw_b_t = np.zeros(3, dtype=np.float64)

            b_a.last_crosswash_world_n = cw_a_f.copy()
            b_b.last_crosswash_world_n = cw_b_f.copy()
            self._peak_crosswash_n = max(
                self._peak_crosswash_n,
                float(np.linalg.norm(cw_a_f)),
                float(np.linalg.norm(cw_b_f)),
            )

            sub_cache: list[tuple[Any, ...]] = []
            for b, act_i, cw_f, cw_t in (
                (b_a, acts[0], cw_a_f, cw_a_t),
                (b_b, acts[1], cw_b_f, cw_b_t),
            ):
                # Once a booster has landed, force engine cutoff while the partner finishes
                eff_act = (
                    np.array([-1.0, 0.0, 0.0, 0.0], dtype=np.float64)
                    if b.outcome is not None
                    else act_i
                )
                alt_agl = self._alt_agl(b)
                b.leg_deploy = max(
                    b.leg_deploy, float(np.clip((18.0 - alt_agl) / 10.0, 0.0, 1.0))
                )
                atmo = self.atmosphere.sample(alt_agl)
                wind_w = self.wind.wind_at(alt_agl)
                rot = self._rot(b)
                lin_vel, ang_vel_w = self._velocities_world(b)
                ang_vel_b = rot.T @ ang_vel_w
                ang_accel_b = np.clip(
                    (ang_vel_b - b.prev_ang_vel_body) / self.physics_dt_s, -15.0, 15.0
                )
                b.prev_ang_vel_body = ang_vel_b.copy()

                prop_out = b.propulsion.step(
                    dt_s=self.physics_dt_s,
                    action=eff_act,
                    ambient_pressure_pa=atmo.pressure_pa,
                    ambient_temp_k=atmo.temperature_k,
                    com_body_m=b.mass_props.com_body_m,
                    altitude_agl_m=alt_agl,
                    rot_body_to_world=rot,
                )
                b.last_thrust_n = prop_out.thrust_n
                aero_out = b.aerodynamics.compute(
                    vel_world_mps=lin_vel,
                    ang_vel_body_radps=ang_vel_b,
                    rot_body_to_world=rot,
                    wind_world_mps=wind_w,
                    atmo=atmo,
                    com_body_m=b.mass_props.com_body_m,
                    leg_deploy=b.leg_deploy,
                    sutton_graves_k=self.atmosphere.planet.sutton_graves_k,
                )

                if self._enable_slosh:
                    proper_a = (
                        prop_out.thrust_vector_body_n
                        + aero_out.force_body_n
                        + np.array([0.0, 0.0, b.last_ground_contact_n])
                    ) / max(1.0, b.mass_props.total_mass_kg)
                    slosh_out = b.slosh.step(
                        dt_s=self.physics_dt_s,
                        lox_kg=prop_out.lox_kg,
                        rp1_kg=prop_out.rp1_kg,
                        total_mass_kg=b.mass_props.total_mass_kg,
                        com_z_m=float(b.mass_props.com_body_m[2]),
                        proper_accel_body_mps2=proper_a,
                        ang_accel_body_radps2=ang_accel_b,
                    )
                    slosh_xy = slosh_out.slosh_xy_m
                    slosh_fb = slosh_out.slosh_force_body_n
                    slosh_tb = slosh_out.slosh_torque_body_nm
                    b.mass_props = compute_mass_properties(
                        self.vehicle_spec,
                        prop_out.lox_kg,
                        prop_out.rp1_kg,
                        lox_com_xy_m=slosh_out.lox_com_xy_m,
                        rp1_com_xy_m=slosh_out.rp1_com_xy_m,
                    )
                else:
                    slosh_xy = np.zeros(2, dtype=np.float64)
                    slosh_fb = np.zeros(3, dtype=np.float64)
                    slosh_tb = np.zeros(3, dtype=np.float64)
                    b.mass_props = compute_mass_properties(
                        self.vehicle_spec, prop_out.lox_kg, prop_out.rp1_kg
                    )

                sync_mujoco_mass_properties(
                    self.model,
                    self.data,
                    b.body_id,
                    b.mass_props,
                    scratch_data=self._const_data,
                )

                total_f_world = (
                    prop_out.thrust_vector_world_n
                    + aero_out.force_world_n
                    + rot @ slosh_fb
                    + cw_f
                )
                total_t_body = (
                    prop_out.total_torque_body_nm + aero_out.torque_body_nm + slosh_tb
                )
                total_t_world = rot @ total_t_body + cw_t
                self.data.xfrc_applied[b.body_id, 0:3] = total_f_world
                self.data.xfrc_applied[b.body_id, 3:6] = total_t_world

                sub_cache.append(
                    (
                        b,
                        atmo,
                        wind_w,
                        prop_out,
                        aero_out,
                        total_t_body,
                        slosh_xy,
                        slosh_fb,
                    )
                )

            mujoco.mj_step(self.model, self.data)
            self._steps += 1
            mujoco.mj_forward(self.model, self.data)

            sep_now = self._separation_m()
            self._min_separation_m = min(self._min_separation_m, sep_now)

            for (
                b,
                atmo,
                wind_w,
                prop_out,
                aero_out,
                total_t_body,
                slosh_xy,
                slosh_fb,
            ) in sub_cache:
                support_f = self._classify_booster(b, sep_now)
                b.last_ground_contact_n = support_f
                th_out = b.thermal.step(
                    dt_s=self.physics_dt_s,
                    air_density_kgm3=atmo.density_kgm3,
                    airspeed_mps=float(np.linalg.norm(aero_out.relative_vel_world_mps)),
                    ambient_temp_k=atmo.temperature_k,
                    throttle=prop_out.throttle,
                    total_mass_kg=b.mass_props.total_mass_kg,
                    thrust_body_n=prop_out.thrust_vector_body_n,
                    aero_force_body_n=aero_out.force_body_n,
                    bending_torque_body_nm=total_t_body,
                    ground_contact_n=support_f,
                    leg_deploy=b.leg_deploy,
                    sutton_graves_k=self.atmosphere.planet.sutton_graves_k,
                )
                b.last_physics = self._build_physics_dict(
                    b,
                    thrust_n=prop_out.thrust_n,
                    thrust_world=prop_out.thrust_vector_world_n,
                    gimbal_rad=prop_out.gimbal_rad,
                    rcs_torque_body=prop_out.rcs_torque_body_nm,
                    wind_world=wind_w,
                    drag_world=aero_out.force_world_n,
                    gravity_world=g_world,
                    cop_body=aero_out.cop_body_m,
                    q_pa=aero_out.dynamic_pressure_pa,
                    rho_kgm3=atmo.density_kgm3,
                    mach=aero_out.mach,
                    nozzle_temp_k=th_out.nozzle_temp_k,
                    ground_contact_n=support_f,
                    thermal_out=th_out,
                    slosh_xy=slosh_xy,
                    slosh_force_b=slosh_fb,
                )

            if b_a.outcome is not None and b_b.outcome is not None:
                break
            if self._steps >= self._horizon_steps:
                if b_a.outcome is None:
                    b_a.outcome = "timeout"
                if b_b.outcome is None:
                    b_b.outcome = "timeout"
                break

        both_done = b_a.outcome is not None and b_b.outcome is not None
        truncated = both_done and ("timeout" in (b_a.outcome, b_b.outcome))
        terminated = both_done and not truncated
        self._done = both_done

        reward = 0.0
        for b in self.boosters:
            pos = self._pos(b)
            err = float(np.linalg.norm(pos - b.pad_pos_m))
            reward -= 0.02 * err
            if b.outcome == "landed":
                reward += 100.0
            elif b.outcome in ("crashed", "out_of_bounds"):
                reward -= 100.0
        if self._separation_m() < MIN_SAFE_SEPARATION_M:
            reward -= 5.0

        return (
            self._full_obs(),
            float(reward),
            terminated,
            truncated,
            self._build_info(),
        )


class _SingleBoosterPilot:
    """Physics-aware TVC/RCS landing controller for one booster in the dual formation."""

    def __init__(
        self,
        spec: VehicleSpec,
        pad_pos_m: tuple[float, float, float],
        gravity: float,
        dt_s: float,
    ) -> None:
        self.spec = spec
        self.pad_pos = np.array(pad_pos_m, dtype=np.float64)
        self.gravity = float(gravity)
        self.dt_s = float(dt_s)
        self._vz_int = 0.0
        self._last_vz: float | None = None
        self._latched = False

    def reset(self) -> None:
        self._vz_int = 0.0
        self._last_vz = None
        self._latched = False

    def compute_action(
        self,
        obs22: np.ndarray,
        phys: dict[str, Any],
        *,
        sync_vz_bias_mps: float = 0.0,
        crosswash_world_n: np.ndarray | None = None,
        x_safety_bound: tuple[float | None, float | None] = (None, None),
    ) -> np.ndarray:
        o = np.asarray(obs22, dtype=np.float64)
        pos = o[0:3]
        vel = o[3:6]
        quat = o[6:10]
        ang_vel = o[10:13]
        fuel_frac = float(np.clip(o[13], 0.0, 1.0))
        com_z = float(o[14])
        gimbal_now = o[18:20]
        alt_agl = float(o[21])

        rot_b2w = _quat_to_rotmat(quat)
        rot_w2b = rot_b2w.T
        tilt = math.acos(float(np.clip(rot_b2w[2, 2], -1.0, 1.0)))
        omega_b = rot_w2b @ ang_vel

        mass_kg = float(
            phys.get(
                "mass_kg",
                self.spec.dry_mass_kg + fuel_frac * self.spec.max_propellant_kg,
            )
        )
        g_vec = phys.get("gravity_world_mps2")
        gravity = max(0.1, float(-g_vec[2])) if g_vec is not None else self.gravity
        inertia_diag = phys.get("inertia_diag_kgm2")
        if inertia_diag is not None:
            i_xy = max(10.0, 0.5 * float(inertia_diag[0] + inertia_diag[1]))
        else:
            i_xy = max(10.0, mass_kg * (self.spec.hull_length_m**2 / 12.0))
        com_body = (
            np.asarray(phys["com_body_m"], dtype=np.float64)
            if "com_body_m" in phys
            else np.array([0.0, 0.0, com_z], dtype=np.float64)
        )
        lever_arm_m = max(0.5, float(com_body[2]) - self.spec.nozzle_z_m)

        pos_xy = pos[:2] - self.pad_pos[:2]
        vel_xy = vel[:2]
        horiz_dist = float(np.linalg.norm(pos_xy))
        horiz_speed = float(np.linalg.norm(vel_xy))
        vz = float(vel[2])

        ground_contact_n = float(phys.get("ground_contact_n", 0.0) or 0.0)
        on_pad = (
            (alt_agl <= 0.05 or ground_contact_n > 0.05 * mass_kg * gravity)
            and horiz_dist <= PAD_RADIUS_M
            and abs(vz) <= 0.70
            and horiz_speed <= 0.70
            and tilt <= math.radians(6.5)
        )
        if on_pad:
            self._latched = True
        elif alt_agl > 1.2:
            self._latched = False
        if self._latched:
            return np.array(
                [-1.0, 0.0, 0.0, float(np.clip(-2.5 * omega_b[2], -1.0, 1.0))],
                dtype=np.float32,
            )

        max_thrust = self.spec.max_thrust_n
        min_throttle = self.spec.min_throttle
        max_accel = max_thrust / max(1.0, mass_kg)
        net_brake = max(0.6, 0.80 * max_accel - gravity)
        h_pos = max(0.0, alt_agl)

        lat_urg = max(0.0, horiz_dist - 0.8) + 0.45 * max(0.0, horiz_speed - 0.5)
        divert_buf = min(12.0, 1.15 * lat_urg)
        eff_alt = max(0.0, h_pos - divert_buf)

        if h_pos <= 4.5 and divert_buf < 0.6:
            f_frac = float(np.clip(h_pos / 4.5, 0.0, 1.0))
            target_vz = -(0.55 + f_frac * 0.95)
        elif divert_buf >= 0.6 and h_pos < divert_buf + 3.0:
            target_vz = float(np.clip(0.6 * (divert_buf + 1.5 - h_pos), -1.0, 3.5))
        else:
            v_brake = math.sqrt(2.0 * 0.42 * net_brake * eff_alt)
            v_glide = 0.27 * eff_alt + 0.55
            target_vz = -max(0.55, min(14.5, v_brake, v_glide))
            # Apply gentle synchronization bias only while comfortably airborne
            if h_pos > 3.5:
                target_vz = float(np.clip(target_vz + sync_vz_bias_mps, -15.0, -0.4))

        vz_err = target_vz - vz
        vz_deriv = 0.0 if self._last_vz is None else (vz - self._last_vz) / self.dt_s
        self._last_vz = vz
        self._vz_int = float(np.clip(self._vz_int + vz_err * self.dt_s, -3.5, 3.5))
        az_cmd = max(
            0.15 * gravity,
            gravity + 2.0 * vz_err + 0.25 * self._vz_int - 0.08 * vz_deriv,
        )

        # Horizontal guidance with corridor safety + plume cross-wash & drag feedforward
        lat_cap = min(7.0, max(1.0, 0.26 * h_pos + 0.6))
        v_xy_cmd = -0.28 * pos_xy
        x_lo, x_hi = x_safety_bound
        if x_lo is not None and float(pos[0]) < x_lo:
            v_xy_cmd[0] += 1.5 * (x_lo - float(pos[0]))
        if x_hi is not None and float(pos[0]) > x_hi:
            v_xy_cmd[0] += 1.5 * (x_hi - float(pos[0]))
        v_xy_n = float(np.linalg.norm(v_xy_cmd))
        if v_xy_n > lat_cap:
            v_xy_cmd *= lat_cap / v_xy_n

        drag_xy = (
            np.asarray(phys["drag_world_n"], dtype=np.float64)[:2] / mass_kg
            if "drag_world_n" in phys
            else np.zeros(2, dtype=np.float64)
        )
        cw_xy = (
            np.asarray(crosswash_world_n, dtype=np.float64)[:2] / mass_kg
            if crosswash_world_n is not None
            else np.zeros(2, dtype=np.float64)
        )
        a_xy_cmd = 0.90 * (v_xy_cmd - vel_xy) - 0.85 * drag_xy - 0.90 * cw_xy

        max_tilt = (
            math.radians(2.5)
            if (h_pos < 4.0 and horiz_dist < 2.0 and horiz_speed < 0.5)
            else math.radians(16.0)
        )
        az_ref = max(az_cmd, gravity)
        max_lat_a = az_ref * math.tan(max_tilt)
        a_xy_n = float(np.linalg.norm(a_xy_cmd))
        if a_xy_n > max_lat_a and a_xy_n > 1e-9:
            a_xy_cmd *= max_lat_a / a_xy_n

        accel_des = np.array([a_xy_cmd[0], a_xy_cmd[1], az_ref], dtype=np.float64)
        u_des_world = accel_des / max(1e-6, float(np.linalg.norm(accel_des)))

        cos_z = max(0.5, float(rot_b2w[2, 2]))
        thrust_des = mass_kg * max(
            math.hypot(a_xy_cmd[0], a_xy_cmd[1], az_cmd), az_cmd / cos_z
        )
        thrust_cmd = float(np.clip(thrust_des, min_throttle * max_thrust, max_thrust))
        throttle_cmd = _map_thrust_to_throttle_cmd(
            thrust_cmd, max_thrust, min_throttle, allow_cutoff=False
        )

        u_des_body = rot_w2b @ u_des_world
        sin_err = math.hypot(float(u_des_body[0]), float(u_des_body[1]))
        err_angle = math.atan2(sin_err, float(u_des_body[2]))
        scale = (err_angle / sin_err) if sin_err > 1e-6 else 1.0
        e_xy = np.array(
            [-float(u_des_body[1]) * scale, float(u_des_body[0]) * scale],
            dtype=np.float64,
        )
        omega_des_xy = 1.65 * e_xy
        om_n = float(np.linalg.norm(omega_des_xy))
        if om_n > 0.42:
            omega_des_xy *= 0.42 / om_n

        t_eff = max(thrust_cmd, 0.25 * max_thrust)
        alpha_max = (lever_arm_m * t_eff * math.sin(self.spec.max_gimbal_rad)) / i_xy
        rate_kd = min(2.6, max(1.2, 2.2 * math.sqrt(max(0.1, alpha_max))))
        alpha_xy = rate_kd * (omega_des_xy - omega_b[:2])

        tau_x = i_xy * float(alpha_xy[0]) + float(com_body[1]) * t_eff
        tau_y = i_xy * float(alpha_xy[1]) - float(com_body[0]) * t_eff
        denom = lever_arm_m * t_eff
        pitch_rad = math.asin(float(np.clip(tau_y / denom, -0.99, 0.99)))
        yaw_rad = math.asin(float(np.clip(tau_x / denom, -0.99, 0.99)))
        pitch_cmd = (pitch_rad - 0.05 * float(gimbal_now[0])) / max(
            1e-4, self.spec.max_gimbal_rad
        )
        yaw_cmd = (yaw_rad - 0.05 * float(gimbal_now[1])) / max(
            1e-4, self.spec.max_gimbal_rad
        )
        rcs_roll = float(np.clip(-2.5 * float(omega_b[2]), -1.0, 1.0))

        return np.clip([throttle_cmd, pitch_cmd, yaw_cmd, rcs_roll], -1.0, 1.0).astype(
            np.float32
        )


class DualBoosterCoordinator:
    """Synchronized twin-booster GNC coordinator with cross-wash & separation safety."""

    def __init__(self, env: DualBoosterEnv | None = None) -> None:
        if env is not None:
            spec = env.vehicle_spec
            gravity = env.gravity.g0_mps2
            dt_s = env.control_dt_s
        else:
            spec = build_vehicle_spec("al_li_2195", engine_cluster="1_engine")
            gravity = 9.80665
            dt_s = 0.02
        self.pilot_a = _SingleBoosterPilot(spec, LZ1_POS_M, gravity, dt_s)
        self.pilot_b = _SingleBoosterPilot(spec, LZ2_POS_M, gravity, dt_s)

    def reset(self) -> None:
        self.pilot_a.reset()
        self.pilot_b.reset()

    def compute_action(
        self, obs: np.ndarray, info: dict[str, Any] | None = None
    ) -> np.ndarray:
        """Compute synchronized 8D action `[act_a(4), act_b(4)]`."""
        o = np.asarray(obs, dtype=np.float64)
        obs_a = o[0:22]
        obs_b = o[22:44]
        phys_a = info.get("physics_a", {}) if isinstance(info, dict) else {}
        phys_b = info.get("physics_b", {}) if isinstance(info, dict) else {}
        cw_a = info.get("crosswash_a_world_n") if isinstance(info, dict) else None
        cw_b = info.get("crosswash_b_world_n") if isinstance(info, dict) else None

        # Synchronize altitude progression so both boosters touch down nearly simultaneously
        alt_a = float(obs_a[21])
        alt_b = float(obs_b[21])
        alt_diff = alt_a - alt_b
        # Higher booster descends slightly faster (-bias), lower slightly slower (+bias)
        sync_bias = float(np.clip(0.32 * alt_diff, -1.6, 1.6))

        act_a = self.pilot_a.compute_action(
            obs_a,
            phys_a,
            sync_vz_bias_mps=-sync_bias,
            crosswash_world_n=None
            if cw_a is None
            else np.asarray(cw_a, dtype=np.float64),
            x_safety_bound=(None, -4.0),
        )
        act_b = self.pilot_b.compute_action(
            obs_b,
            phys_b,
            sync_vz_bias_mps=+sync_bias,
            crosswash_world_n=None
            if cw_b is None
            else np.asarray(cw_b, dtype=np.float64),
            x_safety_bound=(4.0, None),
        )
        return np.concatenate([act_a, act_b]).astype(np.float32)

    def __call__(
        self, obs: np.ndarray, info: dict[str, Any] | None = None
    ) -> np.ndarray:
        return self.compute_action(obs, info=info)


def run_dual_booster_mission(
    config: DualBoosterConfig | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run a synchronized Falcon-Heavy dual-booster landing and return Telemetry v2 payload."""
    cfg = DualBoosterConfig.from_mapping(config)
    rng = np.random.default_rng(cfg.seed)
    heading = float(rng.uniform(-0.6, 0.6))
    mean_wind = (
        cfg.wind_speed_mps * math.cos(heading),
        cfg.wind_speed_mps * math.sin(heading),
        0.0,
    )

    env = DualBoosterEnv(
        planet=cfg.planet,
        material_preset=cfg.material_preset,
        engine_cluster=cfg.engine_cluster,
        propellant_fraction=cfg.propellant_fraction,
        mean_wind_mps=mean_wind,
        turbulence_intensity=cfg.turbulence_intensity,
        enable_crosswash=cfg.enable_crosswash,
    )
    obs, info = env.reset(seed=cfg.seed)
    coord = DualBoosterCoordinator(env)
    coord.reset()

    samples: list[dict[str, Any]] = []
    step_count = 0

    def _norm_q(raw: np.ndarray) -> list[float]:
        q = [float(v) for v in raw]
        n = math.hypot(*q)
        return [v / n for v in q] if n > 0.0 else [1.0, 0.0, 0.0, 0.0]

    def _append_sample(
        cur_obs: np.ndarray,
        cur_info: dict[str, Any],
        act8: np.ndarray | None,
        is_final: bool,
    ) -> None:
        oa = cur_obs[0:22]
        ob = cur_obs[22:44]
        out_a = cur_info["outcome_a"] if is_final else None
        out_b = cur_info["outcome_b"] if is_final else None
        samples.append(
            {
                "time_s": round(float(cur_info["time"]), 4),
                "rocket": {
                    "position_m": [float(oa[0]), float(oa[1]), float(oa[2])],
                    "orientation_wxyz": _norm_q(oa[6:10]),
                },
                "action": None if act8 is None else [float(v) for v in act8[0:4]],
                "outcome": out_a,
                "physics": dict(cur_info["physics_a"]),
                "booster_b": {
                    "rocket": {
                        "position_m": [float(ob[0]), float(ob[1]), float(ob[2])],
                        "orientation_wxyz": _norm_q(ob[6:10]),
                    },
                    "action": None if act8 is None else [float(v) for v in act8[4:8]],
                    "outcome": out_b,
                    "physics": dict(cur_info["physics_b"]),
                },
                "separation_m": round(float(cur_info["separation_m"]), 3),
                "crosswash_a_n": round(float(cur_info["crosswash_a_n"]), 2),
                "crosswash_b_n": round(float(cur_info["crosswash_b_n"]), 2),
            }
        )

    _append_sample(obs, info, None, False)

    done = False
    while not done:
        action = coord.compute_action(obs, info)
        obs, _r, terminated, truncated, info = env.step(action)
        step_count += 1
        done = bool(terminated or truncated)
        if done or step_count % 2 == 0:
            _append_sample(obs, info, action, done)

    outcome_a = info["outcome_a"] or "timeout"
    outcome_b = info["outcome_b"] or "timeout"
    both_landed = outcome_a == "landed" and outcome_b == "landed"
    t_a = info.get("touchdown_time_a_s")
    t_b = info.get("touchdown_time_b_s")
    sync_delta_s = (
        abs(float(t_a) - float(t_b)) if (t_a is not None and t_b is not None) else 0.0
    )

    err_a = math.hypot(float(obs[0] - LZ1_POS_M[0]), float(obs[1] - LZ1_POS_M[1]))
    err_b = math.hypot(float(obs[22] - LZ2_POS_M[0]), float(obs[23] - LZ2_POS_M[1]))

    return {
        "schema_version": 2,
        "frame": "world_z_up_body_z_thrust_wxyz",
        "units": "SI",
        "mission_type": "dual_booster",
        "config": asdict(cfg),
        "pads": [list(LZ1_POS_M), list(LZ2_POS_M)],
        "pad": {
            "position_m": list(LZ1_POS_M),
            "orientation_wxyz": [1.0, 0.0, 0.0, 0.0],
        },
        "vehicle": env.vehicle_spec.to_metadata(),
        "environment": {
            "planet": env.atmosphere.planet.key,
            "gravity_surface_mps2": float(env.atmosphere.gravity_surface_mps2),
            "mean_wind_mps": [float(v) for v in env.wind.mean_wind_world_mps],
            "turbulence_intensity": float(env.wind.turbulence_intensity),
        },
        "summary": {
            "outcome_a": outcome_a,
            "outcome_b": outcome_b,
            "both_landed": bool(both_landed),
            "sync_delta_s": round(float(sync_delta_s), 3),
            "min_separation_m": round(float(info["min_separation_m"]), 3),
            "error_a_m": round(float(err_a), 3),
            "error_b_m": round(float(err_b), 3),
            "peak_crosswash_n": round(float(info["peak_crosswash_n"]), 2),
            "fuel_a_remaining_pct": round(100.0 * float(obs[13]), 2),
            "fuel_b_remaining_pct": round(100.0 * float(obs[35]), 2),
            "total_time_s": round(float(info["time"]), 3),
        },
        "samples": samples,
    }
