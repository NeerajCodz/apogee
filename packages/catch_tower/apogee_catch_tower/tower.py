"""Mechazilla articulated catch-tower landing environment (`Apogee/CatchTowerLanding-v1`).

Models a legless reusable booster descending into an articulated hydraulic chopsticks
catch tower located at `x = -3.8 m, y = 0.0 m` (height `32.0 m`, catch pivot `z = 16.0 m`),
with real MuJoCo 6-DOF dynamics, shifting CoM/inertia, 3D wind, hydraulic pin arrest
damping, and structural lifting-pin load limits.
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

TOWER_BASE_POS_M: tuple[float, float, float] = (-3.8, 0.0, 0.0)
TOWER_HEIGHT_M: float = 32.0
CATCH_Z_M: float = 16.0
ARM_OPEN_MAX_RAD: float = 0.65
ARM_OPEN_CLAMP_RAD: float = 0.08
OBS_DIM: int = 26
ACTION_DIM: int = 4

_LEGLESS_BOOSTER_XML = """
<mujoco model="apogee_catch_tower_booster">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.005" gravity="0 0 -9.80665" integrator="implicitfast"/>
  <default>
    <geom friction="1.10 0.015 0.001" condim="3"/>
  </default>
  <worldbody>
    <geom name="ground" type="plane" pos="0 0 0" size="300 300 0.1" rgba="0.22 0.24 0.26 1"/>
    <body name="rocket" pos="10 0 64">
      <freejoint name="rocket_free"/>
      <inertial pos="0 0 -0.95" mass="3430.0" diaginertia="48500.0 48500.0 1180.0"/>
      <geom name="rocket_body" type="cylinder" pos="0 0 0" size="0.60 6.0" rgba="0.86 0.88 0.90 1"/>
      <geom name="rocket_nozzle" type="cylinder" pos="0 0 -6.30" size="0.34 0.45" rgba="0.25 0.24 0.26 1"/>
      <site name="nozzle_site" pos="0 0 -6.75" size="0.08"/>
    </body>
  </worldbody>
</mujoco>
"""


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
class TowerArmState:
    """Instantaneous articulated chopsticks carriage and hydraulic pin-load state."""

    arm_height_m: float
    arm_open_rad: float
    clamping: bool
    pin_load_kn: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm_height_m": round(float(self.arm_height_m), 4),
            "arm_open_rad": round(float(self.arm_open_rad), 4),
            "clamping": bool(self.clamping),
            "pin_load_kn": round(float(self.pin_load_kn), 3),
        }


@dataclass(frozen=True)
class CatchTowerConfig:
    """Configuration for a Mechazilla catch-tower landing mission."""

    planet: str = "earth"
    material_preset: str = "steel_304l"
    engine_cluster: str | int = "3_engine"
    wind_speed_mps: float = 4.0
    turbulence_intensity: float = 0.8
    propellant_fraction: float = 0.70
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
        object.__setattr__(self, "seed", int(self.seed))

    @classmethod
    def from_mapping(
        cls, config: CatchTowerConfig | dict[str, Any] | None
    ) -> CatchTowerConfig:
        if config is None:
            return cls()
        if isinstance(config, cls):
            return config
        if not isinstance(config, dict):
            raise TypeError("config must be CatchTowerConfig, dict, or None")
        valid = {
            "planet",
            "material_preset",
            "engine_cluster",
            "wind_speed_mps",
            "turbulence_intensity",
            "propellant_fraction",
            "seed",
        }
        filtered = {k: v for k, v in config.items() if k in valid and v is not None}
        return cls(**filtered)


class CatchTowerEnv(gym.Env):
    """Articulated Mechazilla Catch-Tower 6-DOF MuJoCo environment (`Apogee/CatchTowerLanding-v1`).

    Tower geometry:
      - Mast base: `(-3.8, 0.0, 0.0) m`, height `32.0 m`
      - Chopsticks catch zone center: `(0.0, 0.0, 16.0) m`
      - Arms close smoothly (`0.65 -> 0.08 rad`) and apply hydraulic pin arrest damping
        once the legless booster enters the catch envelope with slow descent and upright attitude.
    """

    metadata: ClassVar[dict[str, Any]] = {"render_modes": []}

    def __init__(
        self,
        *,
        planet: str = "earth",
        material_preset: str = "steel_304l",
        engine_cluster: str | int = "3_engine",
        propellant_fraction: float = 0.70,
        mean_wind_mps: tuple[float, float, float] = (3.5, -1.5, 0.0),
        turbulence_intensity: float = 0.8,
        max_seconds: float = 38.0,
        physics_dt_s: float = 0.005,
        control_substeps: int = 4,
        enable_slosh: bool = True,
        pin_load_limit_kn: float | None = None,
        render_mode: str | None = None,
    ) -> None:
        if render_mode is not None:
            raise ValueError("CatchTowerEnv has no render modes")
        self.physics_dt_s = float(physics_dt_s)
        self.control_substeps = int(control_substeps)
        self.control_dt_s = self.physics_dt_s * self.control_substeps
        self.max_seconds = float(max_seconds)
        self._horizon_steps = max(1, round(self.max_seconds / self.physics_dt_s))
        self.bounds = (110.0, -2.0, 220.0)

        self._default_planet = str(planet)
        self._default_material_preset = str(material_preset)
        self._default_engine_cluster = get_engine_cluster_preset(engine_cluster).key
        self._default_propellant_fraction = float(propellant_fraction)
        self._default_mean_wind = tuple(float(v) for v in mean_wind_mps)
        self._default_turbulence = float(turbulence_intensity)
        self._enable_slosh = bool(enable_slosh)

        self.tower_base_pos_m = np.array(TOWER_BASE_POS_M, dtype=np.float64)
        self.tower_height_m = TOWER_HEIGHT_M
        self.catch_pos_m = np.array([0.0, 0.0, CATCH_Z_M], dtype=np.float64)

        # Compile MuJoCo legless booster model
        self.model = mujoco.MjModel.from_xml_string(_LEGLESS_BOOSTER_XML)
        self.model.opt.timestep = self.physics_dt_s
        self.data = mujoco.MjData(self.model)
        self._const_data = mujoco.MjData(self.model)
        self.rocket = self.model.body("rocket").id

        # Physics subsystems
        self.vehicle_spec: VehicleSpec = build_vehicle_spec(
            self._default_material_preset, engine_cluster=self._default_engine_cluster
        )
        self.atmosphere = AtmosphereModel(self._default_planet)
        self.gravity = GravityModel(self._default_planet)
        self.wind = WindModel(
            self._default_mean_wind, turbulence_intensity=self._default_turbulence
        )
        self.aerodynamics = AerodynamicsModel(self.vehicle_spec)
        self.propulsion = PropulsionModel(
            self.vehicle_spec, engine_cluster=self._default_engine_cluster
        )
        self.slosh = PropellantSloshModel(self.vehicle_spec)
        self.thermal = ThermalAndLoadModel(self.vehicle_spec)

        # Catch window & hydraulic pin arrest parameters
        self.catch_window_xy_m = 1.40
        self.catch_window_z_m = 1.85
        self.catch_max_vz_mps = 3.8
        self.catch_max_vxy_mps = 2.0
        self.catch_max_tilt_rad = math.radians(10.0)
        self.settle_required_s = 0.65
        # Structural lifting-pin load limit (~4.5x dry weight in kN, or custom override)
        self._pin_load_limit_override_kn = (
            None if pin_load_limit_kn is None else float(pin_load_limit_kn)
        )
        self.pin_load_limit_kn = self._compute_pin_load_limit_kn()

        self.action_space = spaces.Box(-1.0, 1.0, (ACTION_DIM,), dtype=np.float32)
        limit = float(np.finfo(np.float32).max)
        low = np.full(OBS_DIM, -limit, dtype=np.float32)
        high = np.full(OBS_DIM, limit, dtype=np.float32)
        low[6:10] = -1.0
        high[6:10] = 1.0
        low[13] = 0.0
        high[13] = 1.0
        low[20] = 0.0
        low[23] = 0.0
        high[23] = 1.0
        low[24] = 0.0
        high[24] = 1.0
        low[25] = 0.0
        self.observation_space = spaces.Box(low, high, dtype=np.float32)

        # Runtime state
        self._arm_height_m = CATCH_Z_M
        self._arm_open_rad = ARM_OPEN_MAX_RAD
        self._clamping = False
        self._pin_load_kn = 0.0
        self._peak_pin_load_kn = 0.0
        self._settled_s = 0.0
        self._steps = 0
        self._done = True
        self._prev_ang_vel_body = np.zeros(3, dtype=np.float64)
        self._mass_props: MassProperties = compute_mass_properties(
            self.vehicle_spec,
            self.vehicle_spec.lox_tank.max_propellant_kg * 0.7,
            self.vehicle_spec.rp1_tank.max_propellant_kg * 0.7,
        )
        self._last_physics: dict[str, Any] = {}

    def _compute_pin_load_limit_kn(self) -> float:
        if self._pin_load_limit_override_kn is not None:
            return self._pin_load_limit_override_kn
        g0 = max(1.625, self.gravity.g0_mps2)
        return round(max(120.0, 4.5 * self.vehicle_spec.dry_mass_kg * g0 / 1000.0), 2)

    def _rotation_matrix(self) -> np.ndarray:
        return self.data.xmat[self.rocket].reshape(3, 3).copy()

    def _canonical_quat(self) -> np.ndarray:
        q = self.data.qpos[3:7].copy()
        n = float(np.linalg.norm(q))
        if n > 0.0:
            q /= n
        if q[0] < 0.0:
            q = -q
        return q

    def _body_velocities_world(self) -> tuple[np.ndarray, np.ndarray]:
        vel6 = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(
            self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.rocket, vel6, 0
        )
        return vel6[3:6].copy(), vel6[0:3].copy()

    def _tilt_rad(self) -> float:
        rot = self._rotation_matrix()
        return math.acos(float(np.clip(rot[2, 2], -1.0, 1.0)))

    def _tower_state(self) -> TowerArmState:
        return TowerArmState(
            arm_height_m=self._arm_height_m,
            arm_open_rad=self._arm_open_rad,
            clamping=self._clamping,
            pin_load_kn=self._pin_load_kn,
        )

    def _obs(self) -> np.ndarray:
        pos = self.data.qpos[:3]
        lin_vel, ang_vel = self._body_velocities_world()
        quat = self._canonical_quat()
        wind = self.wind.wind_at(max(0.0, float(pos[2]) + self.vehicle_spec.nozzle_z_m))
        q_kpa = float(self._last_physics.get("dynamic_pressure_pa", 0.0)) / 1000.0
        alt_above_catch = float(pos[2]) - CATCH_Z_M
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
                self._mass_props.propellant_fraction,
                float(self._mass_props.com_body_m[2]),
                wind[0],
                wind[1],
                wind[2],
                float(self.propulsion.gimbal_rad[0]),
                float(self.propulsion.gimbal_rad[1]),
                q_kpa,
                alt_above_catch,
                self._arm_height_m,
                self._arm_open_rad,
                1.0 if self._clamping else 0.0,
                self._pin_load_kn,
            ],
            dtype=np.float32,
        )

    def _build_physics_dict(
        self,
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
        pin_contact_n: float,
        thermal_out: Any,
        slosh_xy: np.ndarray,
        slosh_force_b: np.ndarray,
    ) -> dict[str, Any]:
        return {
            "mass_kg": float(self._mass_props.total_mass_kg),
            "propellant_kg": float(self._mass_props.propellant_mass_kg),
            "propellant_fraction": float(self._mass_props.propellant_fraction),
            "lox_fraction": float(self._mass_props.lox_fraction),
            "fuel_fraction": float(self._mass_props.rp1_fraction),
            "com_body_m": [float(v) for v in self._mass_props.com_body_m],
            "cop_body_m": [float(v) for v in cop_body],
            "inertia_diag_kgm2": [float(v) for v in self._mass_props.inertia_diag_kgm2],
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
            "leg_deploy": 0.0,
            "ground_contact_n": float(max(0.0, pin_contact_n)),
            "slosh_xy_m": [float(slosh_xy[0]), float(slosh_xy[1])],
            "slosh_force_body_n": [float(v) for v in slosh_force_b],
            "engine_health": [bool(h) for h in self.propulsion.engine_health],
            "engine_throttles": [float(t) for t in self.propulsion.engine_throttles],
            "chamber_pressure_pa": float(self.propulsion.chamber_pressure_pa),
            "exit_pressure_pa": float(self.propulsion.exit_pressure_pa),
            "pressure_ratio": float(self.propulsion.pressure_ratio),
            "g_load": float(thermal_out.g_load),
            "axial_g": float(thermal_out.axial_g),
            "lateral_g": float(thermal_out.lateral_g),
            "stress_ratio": float(thermal_out.stress_ratio),
            "hull_temp_k": float(thermal_out.hull_temp_k),
            "aero_heat_flux_w_m2": float(thermal_out.aero_heat_flux_w_m2),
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

        self.atmosphere = AtmosphereModel(planet)
        self.gravity = GravityModel(planet)
        self.pin_load_limit_kn = self._compute_pin_load_limit_kn()

        mean_wind = opts.get("mean_wind_mps", self._default_mean_wind)
        turb = float(opts.get("turbulence_intensity", self._default_turbulence))
        wind_seed = int(self.np_random.integers(0, 2**31 - 1))
        self.wind.reset(
            seed=wind_seed,
            mean_wind_world_mps=mean_wind,
            turbulence_intensity=turb,
        )

        # Initial approach outside the tower mast envelope (+X side, descending smoothly)
        if "position" in opts:
            pos0 = np.asarray(opts["position"], dtype=np.float64)
        else:
            pos0 = np.array(
                [
                    float(self.np_random.uniform(7.5, 13.5)),
                    float(self.np_random.uniform(-4.5, 4.5)),
                    float(self.np_random.uniform(56.0, 68.0)),
                ],
                dtype=np.float64,
            )
        if "velocity" in opts:
            vel0 = np.asarray(opts["velocity"], dtype=np.float64)
        else:
            vel0 = np.array(
                [
                    float(self.np_random.uniform(-3.0, -0.8)),
                    float(self.np_random.uniform(-1.2, 1.2)),
                    float(self.np_random.uniform(-10.0, -5.5)),
                ],
                dtype=np.float64,
            )
        if "attitude" in opts:
            att0 = np.asarray(opts["attitude"], dtype=np.float64)
        else:
            att0 = np.array(
                [
                    float(self.np_random.uniform(-0.08, 0.08)),
                    float(self.np_random.uniform(-0.08, 0.08)),
                    float(self.np_random.uniform(-0.12, 0.12)),
                ],
                dtype=np.float64,
            )

        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:3] = pos0
        self.data.qvel[:3] = vel0
        mujoco.mju_euler2Quat(self.data.qpos[3:7], np.ascontiguousarray(att0), "xyz")
        self.data.xfrc_applied[:] = 0.0

        alt_init = max(0.0, float(pos0[2]) + self.vehicle_spec.nozzle_z_m)
        atmo0 = self.atmosphere.sample(alt_init)
        self.propulsion.reset(
            propellant_fraction=prop_frac,
            initial_throttle=0.0,
            ambient_temp_k=atmo0.temperature_k,
        )
        self.slosh.reset()
        self.thermal.reset(ambient_temp_k=atmo0.temperature_k)
        self._mass_props = compute_mass_properties(
            self.vehicle_spec, self.propulsion.lox_kg, self.propulsion.rp1_kg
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

        self._arm_height_m = CATCH_Z_M
        self._arm_open_rad = ARM_OPEN_MAX_RAD
        self._clamping = False
        self._pin_load_kn = 0.0
        self._peak_pin_load_kn = 0.0
        self._settled_s = 0.0
        self._steps = 0
        self._done = False

        rot = self._rotation_matrix()
        lin_vel, ang_vel_w = self._body_velocities_world()
        ang_vel_b = rot.T @ ang_vel_w
        self._prev_ang_vel_body = ang_vel_b.copy()
        wind0 = self.wind.wind_at(alt_init)
        aero0 = self.aerodynamics.compute(
            vel_world_mps=lin_vel,
            ang_vel_body_radps=ang_vel_b,
            rot_body_to_world=rot,
            wind_world_mps=wind0,
            atmo=atmo0,
            com_body_m=self._mass_props.com_body_m,
            leg_deploy=0.0,
            sutton_graves_k=self.atmosphere.planet.sutton_graves_k,
        )
        thermal0 = self.thermal.step(
            dt_s=0.0,
            air_density_kgm3=atmo0.density_kgm3,
            airspeed_mps=float(np.linalg.norm(aero0.relative_vel_world_mps)),
            ambient_temp_k=atmo0.temperature_k,
            throttle=0.0,
            total_mass_kg=self._mass_props.total_mass_kg,
            thrust_body_n=np.zeros(3),
            aero_force_body_n=aero0.force_body_n,
            bending_torque_body_nm=aero0.torque_body_nm,
            ground_contact_n=0.0,
            leg_deploy=0.0,
            sutton_graves_k=self.atmosphere.planet.sutton_graves_k,
        )
        self._last_physics = self._build_physics_dict(
            thrust_n=0.0,
            thrust_world=np.zeros(3),
            gimbal_rad=self.propulsion.gimbal_rad,
            rcs_torque_body=np.zeros(3),
            wind_world=wind0,
            drag_world=aero0.force_world_n,
            gravity_world=self.gravity.vector_world_at(alt_init),
            cop_body=aero0.cop_body_m,
            q_pa=aero0.dynamic_pressure_pa,
            rho_kgm3=atmo0.density_kgm3,
            mach=aero0.mach,
            nozzle_temp_k=thermal0.nozzle_temp_k,
            pin_contact_n=0.0,
            thermal_out=thermal0,
            slosh_xy=np.zeros(2),
            slosh_force_b=np.zeros(3),
        )
        return self._obs(), {
            "outcome": None,
            "time": 0.0,
            "tower_state": self._tower_state().to_dict(),
            "pin_load_limit_kn": self.pin_load_limit_kn,
            "vehicle": self.vehicle_spec.to_metadata(),
            "environment": {
                "planet": self.atmosphere.planet.key,
                "gravity_surface_mps2": float(self.atmosphere.gravity_surface_mps2),
                "mean_wind_mps": [float(v) for v in self.wind.mean_wind_world_mps],
                "turbulence_intensity": float(self.wind.turbulence_intensity),
            },
            "physics": dict(self._last_physics),
        }

    def _update_chopsticks_and_arrest(
        self,
        *,
        dt_s: float,
        pos: np.ndarray,
        lin_vel: np.ndarray,
        ang_vel_world: np.ndarray,
        rot: np.ndarray,
        mass_kg: float,
        g_mag: float,
    ) -> tuple[np.ndarray, np.ndarray, float, bool]:
        """Update articulated chopstick arms and compute hydraulic pin arrest wrench.

        Returns `(force_world_n, torque_world_nm, pin_load_kn, pin_overload)`.
        """
        r_xy = math.hypot(float(pos[0]), float(pos[1]))
        dz = float(pos[2]) - CATCH_Z_M
        tilt = math.acos(float(np.clip(rot[2, 2], -1.0, 1.0)))
        v_xy = math.hypot(float(lin_vel[0]), float(lin_vel[1]))
        vz = float(lin_vel[2])

        # Carriage altitude smoothly tracks booster altitude inside catch corridor
        if self._clamping:
            target_h = CATCH_Z_M
        elif r_xy < 6.0 and pos[2] < 28.0:
            target_h = float(np.clip(pos[2], 13.5, 20.5))
        else:
            target_h = CATCH_Z_M
        max_dh = 2.4 * dt_s
        self._arm_height_m += float(
            np.clip(target_h - self._arm_height_m, -max_dh, max_dh)
        )

        # Check catch window engagement
        if not self._clamping:
            in_catch_box = (
                r_xy <= self.catch_window_xy_m
                and abs(dz) <= self.catch_window_z_m
                and abs(vz) <= self.catch_max_vz_mps
                and v_xy <= self.catch_max_vxy_mps
                and tilt <= self.catch_max_tilt_rad
            )
            if in_catch_box:
                self._clamping = True

        # Arm closure kinematics (0.65 rad open -> 0.24 rad pre-close -> 0.08 rad clamped)
        if self._clamping:
            target_open = ARM_OPEN_CLAMP_RAD
            close_rate = 1.65
        elif r_xy < 3.5 and -2.5 <= dz <= 7.5:
            prox = float(np.clip(1.0 - max(0.0, dz) / 7.5, 0.0, 1.0))
            target_open = ARM_OPEN_MAX_RAD - prox * (ARM_OPEN_MAX_RAD - 0.24)
            close_rate = 0.85
        else:
            target_open = ARM_OPEN_MAX_RAD
            close_rate = 0.65
        max_da = close_rate * dt_s
        self._arm_open_rad += float(
            np.clip(target_open - self._arm_open_rad, -max_da, max_da)
        )

        if not self._clamping:
            self._pin_load_kn = 0.0
            return (
                np.zeros(3, dtype=np.float64),
                np.zeros(3, dtype=np.float64),
                0.0,
                False,
            )

        # Critically-damped hydraulic cylinder pin arrest once clamped
        # Natural frequency wn_z = 3.2 rad/s, zeta = 1.15 -> smooth no-bounce arrest
        wn_z = 3.2
        k_z = mass_kg * wn_z * wn_z
        c_z = 2.0 * 1.15 * mass_kg * wn_z
        f_z = max(0.0, mass_kg * g_mag + k_z * (CATCH_Z_M - float(pos[2])) - c_z * vz)

        wn_xy = 2.6
        k_xy = mass_kg * wn_xy * wn_xy
        c_xy = 2.0 * 1.10 * mass_kg * wn_xy
        f_x = -k_xy * float(pos[0]) - c_xy * float(lin_vel[0])
        f_y = -k_xy * float(pos[1]) - c_xy * float(lin_vel[1])

        f_hyd_world = np.array([f_x, f_y, f_z], dtype=np.float64)

        # Pin-seat alignment torque keeps booster upright on the dual steel rails
        i_xy = 0.5 * float(
            self._mass_props.inertia_diag_kgm2[0]
            + self._mass_props.inertia_diag_kgm2[1]
        )
        body_z = rot[:, 2]
        world_z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        tilt_err_world = np.cross(body_z, world_z)
        tau_hyd_world = (3.5 * i_xy) * tilt_err_world - (2.8 * i_xy) * ang_vel_world
        tau_hyd_world[2] = (
            -2.2
            * float(self._mass_props.inertia_diag_kgm2[2])
            * float(ang_vel_world[2])
        )

        pin_load_kn = float(np.linalg.norm(f_hyd_world)) / 1000.0
        self._pin_load_kn = pin_load_kn
        self._peak_pin_load_kn = max(self._peak_pin_load_kn, pin_load_kn)
        pin_overload = pin_load_kn > self.pin_load_limit_kn
        return f_hyd_world, tau_hyd_world, pin_load_kn, pin_overload

    def _classify(self, *, pin_overload: bool) -> str | None:
        if pin_overload:
            return "crashed"
        # Ground collision (legless booster has no landing legs!)
        if self.data.ncon > 0:
            return "crashed"

        pos = self.data.qpos[:3]
        x, y, z = float(pos[0]), float(pos[1]), float(pos[2])

        # Tower mast structural collision check (mast at x=-3.8, width ~2.4m, height 32m)
        if x < -2.1 and abs(y) < 1.65 and z < self.tower_height_m + 5.5:
            return "crashed"
        # Nozzle ground impact guard
        if z + self.vehicle_spec.nozzle_z_m <= 0.05:
            return "crashed"

        # Caught confirmation: clamped, settled at z = 16 m, low velocity, upright
        lin_vel, ang_vel = self._body_velocities_world()
        speed = float(np.linalg.norm(lin_vel))
        r_xy = math.hypot(x, y)
        tilt = self._tilt_rad()
        if (
            self._clamping
            and self._arm_open_rad <= ARM_OPEN_CLAMP_RAD + 0.04
            and abs(z - CATCH_Z_M) <= 0.70
            and r_xy <= 0.85
            and speed <= 0.45
            and tilt <= math.radians(6.0)
            and float(np.linalg.norm(ang_vel)) <= 0.35
        ):
            self._settled_s += self.physics_dt_s
        else:
            self._settled_s = 0.0

        if self._settled_s >= self.settle_required_s - 1e-9:
            return "caught"

        xy_lim, z_lo, z_hi = self.bounds
        if abs(x) > xy_lim or abs(y) > xy_lim or not (z_lo <= z <= z_hi):
            return "out_of_bounds"
        if self._steps >= self._horizon_steps:
            return "timeout"
        return None

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._done:
            raise RuntimeError("reset is required before stepping CatchTowerEnv")
        act = np.asarray(action, dtype=np.float64)
        if (
            act.shape != (ACTION_DIM,)
            or not np.isfinite(act).all()
            or np.any(np.abs(act) > 1.0)
        ):
            raise ValueError("action must be 4 finite values in [-1, 1]")

        outcome: str | None = None
        pin_overload = False
        for _ in range(self.control_substeps):
            pos = self.data.qpos[:3].copy()
            alt_agl = max(0.0, float(pos[2]) + self.vehicle_spec.nozzle_z_m)
            atmo = self.atmosphere.sample(alt_agl)
            g_world = self.gravity.vector_world_at(alt_agl)
            g_mag = float(-g_world[2])
            self.model.opt.gravity[:] = g_world

            self.wind.step(self.physics_dt_s)
            wind_world = self.wind.wind_at(alt_agl)

            rot = self._rotation_matrix()
            lin_vel, ang_vel_w = self._body_velocities_world()
            ang_vel_b = rot.T @ ang_vel_w
            ang_accel_b = np.clip(
                (ang_vel_b - self._prev_ang_vel_body) / self.physics_dt_s, -15.0, 15.0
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
            aero_out = self.aerodynamics.compute(
                vel_world_mps=lin_vel,
                ang_vel_body_radps=ang_vel_b,
                rot_body_to_world=rot,
                wind_world_mps=wind_world,
                atmo=atmo,
                com_body_m=self._mass_props.com_body_m,
                leg_deploy=0.0,
                sutton_graves_k=self.atmosphere.planet.sutton_graves_k,
            )

            if self._enable_slosh:
                proper_accel_b = (
                    prop_out.thrust_vector_body_n + aero_out.force_body_n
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
                    self.vehicle_spec, prop_out.lox_kg, prop_out.rp1_kg
                )

            sync_mujoco_mass_properties(
                self.model,
                self.data,
                self.rocket,
                self._mass_props,
                scratch_data=self._const_data,
            )

            f_hyd_w, tau_hyd_w, pin_load_kn, pin_overload = (
                self._update_chopsticks_and_arrest(
                    dt_s=self.physics_dt_s,
                    pos=pos,
                    lin_vel=lin_vel,
                    ang_vel_world=ang_vel_w,
                    rot=rot,
                    mass_kg=self._mass_props.total_mass_kg,
                    g_mag=g_mag,
                )
            )

            total_force_world = (
                prop_out.thrust_vector_world_n
                + aero_out.force_world_n
                + rot @ slosh_force_b
                + f_hyd_w
            )
            total_torque_body = (
                prop_out.total_torque_body_nm + aero_out.torque_body_nm + slosh_torque_b
            )
            total_torque_world = rot @ total_torque_body + tau_hyd_w

            self.data.xfrc_applied[self.rocket, 0:3] = total_force_world
            self.data.xfrc_applied[self.rocket, 3:6] = total_torque_world

            mujoco.mj_step(self.model, self.data)
            self._steps += 1
            mujoco.mj_forward(self.model, self.data)

            thermal_out = self.thermal.step(
                dt_s=self.physics_dt_s,
                air_density_kgm3=atmo.density_kgm3,
                airspeed_mps=float(np.linalg.norm(aero_out.relative_vel_world_mps)),
                ambient_temp_k=atmo.temperature_k,
                throttle=prop_out.throttle,
                total_mass_kg=self._mass_props.total_mass_kg,
                thrust_body_n=prop_out.thrust_vector_body_n,
                aero_force_body_n=aero_out.force_body_n,
                bending_torque_body_nm=total_torque_body,
                ground_contact_n=pin_load_kn * 1000.0,
                leg_deploy=0.0,
                sutton_graves_k=self.atmosphere.planet.sutton_graves_k,
            )

            self._last_physics = self._build_physics_dict(
                thrust_n=prop_out.thrust_n,
                thrust_world=prop_out.thrust_vector_world_n,
                gimbal_rad=prop_out.gimbal_rad,
                rcs_torque_body=prop_out.rcs_torque_body_nm,
                wind_world=wind_world,
                drag_world=aero_out.force_world_n,
                gravity_world=g_world,
                cop_body=aero_out.cop_body_m,
                q_pa=aero_out.dynamic_pressure_pa,
                rho_kgm3=atmo.density_kgm3,
                mach=aero_out.mach,
                nozzle_temp_k=thermal_out.nozzle_temp_k,
                pin_contact_n=pin_load_kn * 1000.0,
                thermal_out=thermal_out,
                slosh_xy=slosh_xy,
                slosh_force_b=slosh_force_b,
            )

            outcome = self._classify(pin_overload=pin_overload)
            if outcome is not None:
                break

        pos_now = self.data.qpos[:3]
        dist_catch = float(np.linalg.norm(pos_now - self.catch_pos_m))
        tilt_now = self._tilt_rad()
        reward = -0.04 * dist_catch - 0.5 * (tilt_now * tilt_now)
        if self._clamping:
            reward += 2.0
        if outcome == "caught":
            reward += 200.0
        elif outcome in ("crashed", "out_of_bounds"):
            reward -= 120.0
        elif outcome == "timeout":
            reward -= 40.0

        self._done = outcome is not None
        info = {
            "outcome": outcome,
            "time": float(self.data.time),
            "tower_state": self._tower_state().to_dict(),
            "pin_load_limit_kn": self.pin_load_limit_kn,
            "physics": dict(self._last_physics),
        }
        return (
            self._obs(),
            float(reward),
            outcome in ("caught", "crashed", "out_of_bounds"),
            outcome == "timeout",
            info,
        )


class CatchTowerAutopilot:
    """Precision TVC/RCS autopilot guiding a legless booster into Mechazilla chopsticks."""

    def __init__(self, env: CatchTowerEnv | None = None) -> None:
        self._vz_integral = 0.0
        self._last_vz: float | None = None
        if env is not None:
            self.spec = env.vehicle_spec
            self.gravity_mps2 = env.gravity.g0_mps2
            self.dt_s = env.control_dt_s
        else:
            self.spec = build_vehicle_spec("steel_304l", engine_cluster="3_engine")
            self.gravity_mps2 = 9.80665
            self.dt_s = 0.02

    def reset(self) -> None:
        self._vz_integral = 0.0
        self._last_vz = None

    def compute_action(
        self, obs: np.ndarray, info: dict[str, Any] | None = None
    ) -> np.ndarray:
        """Compute 4D TVC/RCS action to descend into the `(0, 0, 16 m)` catch envelope."""
        o = np.asarray(obs, dtype=np.float64)
        phys = info.get("physics", {}) if isinstance(info, dict) else {}
        tower_state = info.get("tower_state", {}) if isinstance(info, dict) else {}

        pos = o[0:3]
        vel = o[3:6]
        quat = o[6:10]
        ang_vel = o[10:13]
        fuel_frac = float(np.clip(o[13], 0.0, 1.0))
        com_z = float(o[14])
        gimbal_now = o[18:20]
        clamping = bool(tower_state.get("clamping", o[24] > 0.5))

        rot_b2w = _quat_to_rotmat(quat)
        rot_w2b = rot_b2w.T
        omega_b = rot_w2b @ ang_vel

        # Cut engines cleanly the instant chopsticks clamp onto lifting pins!
        if clamping:
            rcs_roll = float(np.clip(-2.5 * omega_b[2], -1.0, 1.0))
            return np.array([-1.0, 0.0, 0.0, rcs_roll], dtype=np.float32)

        mass_kg = float(
            phys.get(
                "mass_kg",
                self.spec.dry_mass_kg + fuel_frac * self.spec.max_propellant_kg,
            )
        )
        g_vec = phys.get("gravity_world_mps2")
        gravity = max(0.1, float(-g_vec[2])) if g_vec is not None else self.gravity_mps2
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

        max_thrust_n = self.spec.max_thrust_n
        min_throttle = self.spec.min_throttle
        max_accel = max_thrust_n / max(1.0, mass_kg)
        net_brake = max(0.8, 0.80 * max_accel - gravity)

        # Target is catch zone (0, 0, 16.0); stay above z = 24 m until aligned over (0, 0)
        pos_xy = pos[:2]
        vel_xy = vel[:2]
        horiz_dist = float(np.linalg.norm(pos_xy))
        horiz_speed = float(np.linalg.norm(vel_xy))
        alt_above_catch = float(pos[2]) - CATCH_Z_M
        vz = float(vel[2])

        # Lateral-first dogleg: keep clear above the chopsticks while sliding in from +X
        lat_urgency = max(0.0, horiz_dist - 0.55) + 0.55 * max(0.0, horiz_speed - 0.40)
        divert_buffer = min(14.0, 1.35 * lat_urgency)
        eff_alt = max(0.0, alt_above_catch - divert_buffer)

        if alt_above_catch <= 5.0 and divert_buffer < 0.45:
            flare_f = float(np.clip(alt_above_catch / 5.0, 0.0, 1.0))
            target_vz = -(0.55 + flare_f * 1.15)
        elif divert_buffer >= 0.45 and alt_above_catch < divert_buffer + 3.0:
            target_vz = float(
                np.clip(0.65 * (divert_buffer + 1.5 - alt_above_catch), -0.8, 3.5)
            )
        else:
            v_brake = math.sqrt(2.0 * 0.42 * net_brake * eff_alt)
            v_glide = 0.26 * eff_alt + 0.55
            target_vz = -max(0.55, min(14.0, v_brake, v_glide))

        vz_err = target_vz - vz
        vz_deriv = 0.0 if self._last_vz is None else (vz - self._last_vz) / self.dt_s
        self._last_vz = vz
        self._vz_integral = float(
            np.clip(self._vz_integral + vz_err * self.dt_s, -3.0, 3.0)
        )
        az_cmd = max(
            0.15 * gravity,
            gravity + 2.1 * vz_err + 0.25 * self._vz_integral - 0.08 * vz_deriv,
        )

        # Horizontal guidance with tower-avoidance bias (+X clearance when x < -0.8)
        lat_cap = min(6.5, max(0.9, 0.24 * max(0.0, alt_above_catch) + 0.6))
        v_xy_cmd = -0.32 * pos_xy
        if float(pos[0]) < -0.7:
            v_xy_cmd[0] += 1.2 * (-0.7 - float(pos[0]))
        v_xy_n = float(np.linalg.norm(v_xy_cmd))
        if v_xy_n > lat_cap:
            v_xy_cmd *= lat_cap / v_xy_n

        drag_xy = (
            np.asarray(phys["drag_world_n"], dtype=np.float64)[:2] / mass_kg
            if "drag_world_n" in phys
            else np.zeros(2, dtype=np.float64)
        )
        a_xy_cmd = 0.95 * (v_xy_cmd - vel_xy) - 0.85 * drag_xy

        max_tilt = (
            math.radians(3.0)
            if (alt_above_catch < 4.0 and horiz_dist < 1.5)
            else math.radians(15.0)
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
        min_air_t = min_throttle * max_thrust_n
        thrust_cmd = float(np.clip(thrust_des, min_air_t, max_thrust_n))
        throttle_cmd = _map_thrust_to_throttle_cmd(
            thrust_cmd, max_thrust_n, min_throttle, allow_cutoff=False
        )

        # Cascaded attitude -> rate -> TVC gimbal allocation
        u_des_body = rot_w2b @ u_des_world
        sin_err = math.hypot(float(u_des_body[0]), float(u_des_body[1]))
        err_angle = math.atan2(sin_err, float(u_des_body[2]))
        scale = (err_angle / sin_err) if sin_err > 1e-6 else 1.0
        e_xy = np.array(
            [-float(u_des_body[1]) * scale, float(u_des_body[0]) * scale],
            dtype=np.float64,
        )
        omega_des_xy = 1.75 * e_xy
        om_n = float(np.linalg.norm(omega_des_xy))
        if om_n > 0.42:
            omega_des_xy *= 0.42 / om_n

        t_eff = max(thrust_cmd, 0.25 * max_thrust_n)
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

    def __call__(
        self, obs: np.ndarray, info: dict[str, Any] | None = None
    ) -> np.ndarray:
        return self.compute_action(obs, info=info)


def run_catch_tower_mission(
    config: CatchTowerConfig | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run a complete Mechazilla Catch-Tower landing mission and return Telemetry v2 payload."""
    cfg = CatchTowerConfig.from_mapping(config)
    rng = np.random.default_rng(cfg.seed)
    heading = float(rng.uniform(-0.5, 0.5))
    mean_wind = (
        cfg.wind_speed_mps * math.cos(heading),
        cfg.wind_speed_mps * math.sin(heading),
        0.0,
    )

    env = CatchTowerEnv(
        planet=cfg.planet,
        material_preset=cfg.material_preset,
        engine_cluster=cfg.engine_cluster,
        propellant_fraction=cfg.propellant_fraction,
        mean_wind_mps=mean_wind,
        turbulence_intensity=cfg.turbulence_intensity,
    )
    obs, info = env.reset(seed=cfg.seed)
    pilot = CatchTowerAutopilot(env)
    pilot.reset()

    samples: list[dict[str, Any]] = []
    max_tilt_deg = 0.0
    min_arm_open_rad = ARM_OPEN_MAX_RAD
    peak_pin_load_kn = 0.0
    outcome: str | None = None
    step_count = 0

    def _append_sample(
        cur_obs: np.ndarray,
        cur_info: dict[str, Any],
        act_vec: np.ndarray | None,
        final_outcome: str | None,
    ) -> None:
        nonlocal max_tilt_deg, min_arm_open_rad, peak_pin_load_kn
        q = [float(v) for v in cur_obs[6:10]]
        qn = math.hypot(*q)
        if qn > 0.0:
            q = [v / qn for v in q]
        rot = _quat_to_rotmat(np.array(q, dtype=np.float64))
        tilt_deg = math.degrees(math.acos(float(np.clip(rot[2, 2], -1.0, 1.0))))
        max_tilt_deg = max(max_tilt_deg, tilt_deg)

        t_state = dict(cur_info["tower_state"])
        min_arm_open_rad = min(min_arm_open_rad, float(t_state["arm_open_rad"]))
        peak_pin_load_kn = max(peak_pin_load_kn, float(t_state["pin_load_kn"]))

        samples.append(
            {
                "time_s": round(float(cur_info["time"]), 4),
                "rocket": {
                    "position_m": [
                        float(cur_obs[0]),
                        float(cur_obs[1]),
                        float(cur_obs[2]),
                    ],
                    "orientation_wxyz": q,
                },
                "action": None if act_vec is None else [float(v) for v in act_vec],
                "outcome": final_outcome,
                "physics": dict(cur_info["physics"]),
                "tower_state": t_state,
            }
        )

    _append_sample(obs, info, None, None)

    done = False
    while not done:
        action = pilot.compute_action(obs, info)
        obs, _reward, terminated, truncated, info = env.step(action)
        step_count += 1
        done = bool(terminated or truncated)
        outcome = info.get("outcome")
        # Record every 2nd control step (~25 Hz) plus final frame & clamping transition
        if done or step_count % 2 == 0 or info["tower_state"]["clamping"]:
            _append_sample(obs, info, action, outcome if done else None)

    final_pos = [float(obs[0]), float(obs[1]), float(obs[2])]
    catch_err_m = math.hypot(final_pos[0], final_pos[1], final_pos[2] - CATCH_Z_M)
    fuel_pct = round(100.0 * float(obs[13]), 2)

    return {
        "schema_version": 2,
        "frame": "world_z_up_body_z_thrust_wxyz",
        "units": "SI",
        "mission_type": "catch_tower",
        "config": asdict(cfg),
        "tower": {
            "base_pos_m": list(TOWER_BASE_POS_M),
            "height_m": TOWER_HEIGHT_M,
            "catch_z_m": CATCH_Z_M,
        },
        "pad": {
            "position_m": [0.0, 0.0, CATCH_Z_M],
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
            "outcome": outcome or "timeout",
            "caught": outcome == "caught",
            "peak_pin_load_kn": round(float(peak_pin_load_kn), 3),
            "pin_load_limit_kn": float(env.pin_load_limit_kn),
            "final_z_m": round(final_pos[2], 3),
            "catch_error_m": round(float(catch_err_m), 3),
            "min_arm_open_rad": round(float(min_arm_open_rad), 4),
            "fuel_remaining_pct": fuel_pct,
            "max_tilt_deg": round(float(max_tilt_deg), 2),
            "total_time_s": round(float(info["time"]), 3),
        },
        "samples": samples,
    }
