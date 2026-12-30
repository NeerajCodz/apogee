"""Multi-engine rocket cluster propulsion with engine-out asymmetric torque and nozzle expansion."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from apogee_aerodynamics import ground_effect_factor
from apogee_material import (
    EngineClusterPreset,
    VehicleSpec,
    get_engine_cluster_preset,
)

STANDARD_GRAVITY_MPS2 = 9.80665
SEA_LEVEL_PRESSURE_PA = 101_325.0
DEFAULT_EXHAUST_GAMMA = 1.22


def _area_mach_ratio(mach: float, gamma: float) -> float:
    term = (2.0 / (gamma + 1.0)) * (1.0 + 0.5 * (gamma - 1.0) * mach * mach)
    exponent = (gamma + 1.0) / (2.0 * (gamma - 1.0))
    return (1.0 / mach) * (term**exponent)


def solve_supersonic_exit_mach(
    expansion_ratio: float,
    *,
    gamma: float = DEFAULT_EXHAUST_GAMMA,
) -> float:
    """Solve isentropic supersonic area-Mach relation A_e/A_t = f(M_e) for M_e >= 1."""
    eps = float(expansion_ratio)
    if not math.isfinite(eps) or eps < 1.0:
        raise ValueError("expansion_ratio must be finite and >= 1.0")
    if eps == 1.0:
        return 1.0
    lo = 1.0 + 1e-6
    hi = 10.0
    while _area_mach_ratio(hi, gamma) < eps and hi < 100.0:
        hi *= 2.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if _area_mach_ratio(mid, gamma) < eps:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def isentropic_exit_pressure_ratio(
    expansion_ratio: float,
    *,
    gamma: float = DEFAULT_EXHAUST_GAMMA,
) -> float:
    """Return isentropic nozzle exit-to-chamber pressure ratio P_e / P_c."""
    m_e = solve_supersonic_exit_mach(expansion_ratio, gamma=gamma)
    return (1.0 + 0.5 * (gamma - 1.0) * m_e * m_e) ** (-gamma / (gamma - 1.0))


@dataclass(frozen=True)
class EngineClusterOutput:
    """Instantaneous multi-engine cluster forces, torques, nozzle pressure, and burn rate."""

    thrust_n: float
    per_engine_thrust_n: np.ndarray
    per_engine_throttle: np.ndarray
    engine_health: tuple[bool, ...]
    thrust_vector_body_n: np.ndarray
    thrust_vector_world_n: np.ndarray
    tvc_torque_body_nm: np.ndarray
    asymmetric_torque_body_nm: np.ndarray
    rcs_torque_body_nm: np.ndarray
    total_torque_body_nm: np.ndarray
    throttle: float
    gimbal_rad: np.ndarray
    isp_s: float
    mass_flow_kg_s: float
    dm_burned_kg: float
    lox_kg: float
    rp1_kg: float
    nozzle_temp_k: float
    ground_effect_factor: float
    chamber_pressure_pa: float
    exit_pressure_pa: float
    nozzle_expansion_ratio: float
    pressure_ratio: float


class EngineClusterModel:
    """Multi-engine liquid rocket cluster with 1, 3, or 9 Octaweb engines.

    Supports per-engine health (`active: list[bool]`), ignition spool-up ramp &
    shutdown tail-off, `kill_engine(idx)` fault injection producing exact off-center
    asymmetric torque `sum((r_i - r_CoM) x F_i)`, chamber pressure `P_c`, nozzle
    expansion ratio `epsilon`, exit pressure `P_e`, and `pressure_ratio = P_e / max(P_amb, 1.0)`.
    """

    def __init__(
        self,
        spec: VehicleSpec,
        *,
        engine_cluster: str | int | None = None,
        ground_effect_gain: float = 0.10,
        ground_effect_scale_m: float = 3.0,
        spool_up_tau_s: float | None = None,
        shutdown_tau_s: float | None = None,
        engine_out_tau_s: float = 0.05,
        exhaust_gamma: float = DEFAULT_EXHAUST_GAMMA,
    ) -> None:
        self.spec = spec
        cluster_key = spec.engine_cluster if engine_cluster is None else engine_cluster
        self.preset: EngineClusterPreset = get_engine_cluster_preset(cluster_key)
        self.num_engines: int = self.preset.num_engines
        self.engine_positions_body_m: np.ndarray = np.array(
            [[x, y, self.spec.nozzle_z_m] for x, y in self.preset.positions_xy_m],
            dtype=np.float64,
        )
        self.nozzle_expansion_ratio: float = self.preset.nozzle_expansion_ratio
        self.rated_chamber_pressure_pa: float = self.preset.chamber_pressure_pa
        self.exhaust_gamma: float = float(exhaust_gamma)
        self._pe_over_pc: float = isentropic_exit_pressure_ratio(
            self.nozzle_expansion_ratio, gamma=self.exhaust_gamma
        )

        self.ground_effect_gain = float(ground_effect_gain)
        self.ground_effect_scale_m = float(ground_effect_scale_m)
        self.spool_up_tau_s = (
            self.spec.throttle_tau_s
            if spool_up_tau_s is None
            else float(spool_up_tau_s)
        )
        self.shutdown_tau_s = (
            self.spec.throttle_tau_s
            if shutdown_tau_s is None
            else float(shutdown_tau_s)
        )
        self.engine_out_tau_s = max(1e-4, float(engine_out_tau_s))

        self.active: list[bool] = [True] * self.num_engines
        self.engine_throttles: np.ndarray = np.zeros(self.num_engines, dtype=np.float64)
        self.throttle: float = 0.0
        self.gimbal_rad: np.ndarray = np.zeros(2, dtype=np.float64)
        self.lox_kg: float = spec.lox_tank.max_propellant_kg
        self.rp1_kg: float = spec.rp1_tank.max_propellant_kg
        self.nozzle_temp_k: float = 295.0
        self.total_burned_kg: float = 0.0
        self.chamber_pressure_pa: float = 0.0
        self.exit_pressure_pa: float = 0.0
        self.pressure_ratio: float = 0.0

    def reset(
        self,
        *,
        propellant_fraction: float = 0.85,
        initial_throttle: float = 0.0,
        ambient_temp_k: float = 288.15,
    ) -> None:
        """Reset all engines healthy, propellant tanks, gimbal state, and thermal state."""
        frac = float(propellant_fraction)
        if not math.isfinite(frac) or not 0.0 <= frac <= 1.0:
            raise ValueError("propellant_fraction must lie in [0, 1]")
        init_u = min(1.0, max(0.0, float(initial_throttle)))
        self.active = [True] * self.num_engines
        self.engine_throttles = np.full(self.num_engines, init_u, dtype=np.float64)
        self.throttle = init_u
        self.gimbal_rad = np.zeros(2, dtype=np.float64)
        self.lox_kg = self.spec.lox_tank.max_propellant_kg * frac
        self.rp1_kg = self.spec.rp1_tank.max_propellant_kg * frac
        self.nozzle_temp_k = float(ambient_temp_k)
        self.total_burned_kg = 0.0
        self.chamber_pressure_pa = self.rated_chamber_pressure_pa * init_u
        self.exit_pressure_pa = self.chamber_pressure_pa * self._pe_over_pc
        self.pressure_ratio = (
            self.exit_pressure_pa / SEA_LEVEL_PRESSURE_PA if init_u > 0.0 else 0.0
        )

    @property
    def engine_health(self) -> list[bool]:
        return list(self.active)

    @property
    def active_count(self) -> int:
        return sum(1 for ok in self.active if ok)

    @property
    def propellant_kg(self) -> float:
        return self.lox_kg + self.rp1_kg

    def kill_engine(self, idx: int) -> None:
        """Inject an engine-out fault on engine ``idx`` (0 <= idx < num_engines)."""
        if isinstance(idx, bool) or not isinstance(idx, (int, np.integer)):
            raise TypeError(f"engine index must be an integer, got {idx!r}")
        i = int(idx)
        if not 0 <= i < self.num_engines:
            raise ValueError(
                f"engine index {i} out of range for {self.num_engines}-engine cluster"
            )
        self.active[i] = False

    def restore_engine(self, idx: int) -> None:
        """Restore engine ``idx`` back to healthy active status."""
        if isinstance(idx, bool) or not isinstance(idx, (int, np.integer)):
            raise TypeError(f"engine index must be an integer, got {idx!r}")
        i = int(idx)
        if not 0 <= i < self.num_engines:
            raise ValueError(
                f"engine index {i} out of range for {self.num_engines}-engine cluster"
            )
        self.active[i] = True

    def isp_at_pressure(self, ambient_pressure_pa: float) -> float:
        """Interpolate specific impulse between sea level and vacuum."""
        p_ratio = min(1.0, max(0.0, float(ambient_pressure_pa) / SEA_LEVEL_PRESSURE_PA))
        return (
            self.spec.isp_vac_s - (self.spec.isp_vac_s - self.spec.isp_sl_s) * p_ratio
        )

    def _command_to_target_throttle(self, throttle_cmd: float) -> float:
        u = 0.5 * (min(1.0, max(-1.0, float(throttle_cmd))) + 1.0)
        cutoff = 0.02
        if u <= cutoff:
            return 0.0
        return self.spec.min_throttle + (1.0 - self.spec.min_throttle) * (
            (u - cutoff) / (1.0 - cutoff)
        )

    def step(
        self,
        *,
        dt_s: float,
        action: np.ndarray,
        ambient_pressure_pa: float,
        ambient_temp_k: float,
        com_body_m: np.ndarray,
        altitude_agl_m: float,
        rot_body_to_world: np.ndarray,
    ) -> EngineClusterOutput:
        """Advance multi-engine throttles, gimbal, propellant burn, and nozzle pressures."""
        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        isp_s = self.isp_at_pressure(ambient_pressure_pa)

        # 1. Gimbal slew-rate-limited actuator update
        gimbal_target = act[1:3] * self.spec.max_gimbal_rad
        max_delta = self.spec.gimbal_rate_limit_rad_s * dt_s
        delta = np.clip(gimbal_target - self.gimbal_rad, -max_delta, max_delta)
        self.gimbal_rad = np.clip(
            self.gimbal_rad + delta,
            -self.spec.max_gimbal_rad,
            self.spec.max_gimbal_rad,
        )

        # 2. Per-engine ignition spool-up ramp, shutdown tail-off, and flameout
        avail_prop = self.lox_kg + self.rp1_kg
        per_engine_max_n = (self.spec.max_thrust_n / self.num_engines) * (
            isp_s / self.spec.isp_sl_s
        )

        if avail_prop <= 0.0:
            self.engine_throttles[:] = 0.0
            self.throttle = 0.0
            per_engine_base_n = np.zeros(self.num_engines, dtype=np.float64)
            base_thrust_n = 0.0
            mdot = 0.0
            dm_burned = 0.0
        else:
            cmd_target = self._command_to_target_throttle(float(act[0]))
            for i in range(self.num_engines):
                u_cur = float(self.engine_throttles[i])
                if not self.active[i]:
                    u_tgt = 0.0
                    tau = self.engine_out_tau_s
                else:
                    u_tgt = cmd_target
                    tau = self.spool_up_tau_s if u_tgt >= u_cur else self.shutdown_tau_s
                if tau > 0.0:
                    alpha = 1.0 - math.exp(-dt_s / tau)
                    u_new = u_cur + alpha * (u_tgt - u_cur)
                else:
                    u_new = u_tgt
                if u_tgt == 0.0 and u_new < 1e-4:
                    u_new = 0.0
                self.engine_throttles[i] = u_new

            self.throttle = float(np.mean(self.engine_throttles))
            per_engine_base_n = self.engine_throttles * per_engine_max_n
            base_thrust_n = float(np.sum(per_engine_base_n))
            mdot = (
                base_thrust_n / (isp_s * STANDARD_GRAVITY_MPS2)
                if base_thrust_n > 0.0
                else 0.0
            )
            dm_req = mdot * dt_s
            if dm_req > avail_prop and dm_req > 0.0:
                burn_scale = avail_prop / dm_req
                per_engine_base_n = per_engine_base_n * burn_scale
                base_thrust_n *= burn_scale
                mdot = avail_prop / dt_s if dt_s > 0.0 else 0.0
                dm_burned = avail_prop
                self.lox_kg = 0.0
                self.rp1_kg = 0.0
                self.engine_throttles[:] = 0.0
                self.throttle = 0.0
            else:
                dm_burned = dm_req
                lox_share = self.spec.of_mixture_ratio / (
                    1.0 + self.spec.of_mixture_ratio
                )
                dm_lox = min(self.lox_kg, dm_burned * lox_share)
                dm_rp1 = min(self.rp1_kg, dm_burned - dm_lox)
                remainder = dm_burned - (dm_lox + dm_rp1)
                if remainder > 1e-12:
                    extra_lox = min(self.lox_kg - dm_lox, remainder)
                    dm_lox += extra_lox
                    remainder -= extra_lox
                    extra_rp1 = min(self.rp1_kg - dm_rp1, remainder)
                    dm_rp1 += extra_rp1
                self.lox_kg = max(0.0, self.lox_kg - dm_lox)
                self.rp1_kg = max(0.0, self.rp1_kg - dm_rp1)
                dm_burned = dm_lox + dm_rp1

        self.total_burned_kg += dm_burned

        # 3. Ground-effect thrust augmentation near landing pad
        if base_thrust_n > 0.0:
            ge_factor = ground_effect_factor(
                altitude_agl_m,
                gain=self.ground_effect_gain,
                scale_m=self.ground_effect_scale_m,
            )
        else:
            ge_factor = 1.0
        per_engine_thrust_n = per_engine_base_n * ge_factor
        thrust_n = float(np.sum(per_engine_thrust_n))

        # 4. Per-engine thrust vectors & exact multi-engine torque sum((r_i - r_CoM) x F_i)
        gp, gy = float(self.gimbal_rad[0]), float(self.gimbal_rad[1])
        thrust_dir_body = np.array(
            [
                -math.sin(gp) * math.cos(gy),
                math.sin(gy),
                math.cos(gp) * math.cos(gy),
            ],
            dtype=np.float64,
        )
        thrust_body = thrust_n * thrust_dir_body
        thrust_world = rot_body_to_world @ thrust_body

        com = np.asarray(com_body_m, dtype=np.float64)
        tvc_torque_body = np.zeros(3, dtype=np.float64)
        asym_torque_body = np.zeros(3, dtype=np.float64)
        for i in range(self.num_engines):
            f_i = float(per_engine_thrust_n[i]) * thrust_dir_body
            r_i = self.engine_positions_body_m[i]
            tvc_torque_body += np.cross(r_i - com, f_i)
            r_xy = np.array([r_i[0], r_i[1], 0.0], dtype=np.float64)
            asym_torque_body += np.cross(r_xy, f_i)

        # 5. Cold-gas nitrogen RCS roll torque
        rcs_torque_body = np.array(
            [0.0, 0.0, float(act[3]) * self.spec.rcs_roll_torque_nm],
            dtype=np.float64,
        )
        total_torque_body = tvc_torque_body + rcs_torque_body

        # 6. Chamber pressure, isentropic nozzle exit pressure, and plume pressure ratio
        active_throttles = [
            float(self.engine_throttles[i])
            for i in range(self.num_engines)
            if self.engine_throttles[i] > 1e-6
        ]
        mean_firing_u = (
            sum(active_throttles) / len(active_throttles) if active_throttles else 0.0
        )
        self.chamber_pressure_pa = self.rated_chamber_pressure_pa * mean_firing_u
        self.exit_pressure_pa = self.chamber_pressure_pa * self._pe_over_pc
        p_amb = max(float(ambient_pressure_pa), 1.0)
        self.pressure_ratio = (
            self.exit_pressure_pa / p_amb if self.exit_pressure_pa > 0.0 else 0.0
        )

        # 7. Nozzle thermal state
        t_amb = max(120.0, float(ambient_temp_k))
        t_eq = t_amb + (1650.0 - t_amb) * (self.throttle**0.75)
        tau_th = 2.0 if self.throttle > 0.05 else 6.0
        self.nozzle_temp_k += (1.0 - math.exp(-dt_s / tau_th)) * (
            t_eq - self.nozzle_temp_k
        )

        return EngineClusterOutput(
            thrust_n=float(thrust_n),
            per_engine_thrust_n=per_engine_thrust_n,
            per_engine_throttle=self.engine_throttles.copy(),
            engine_health=tuple(self.active),
            thrust_vector_body_n=thrust_body,
            thrust_vector_world_n=thrust_world,
            tvc_torque_body_nm=tvc_torque_body,
            asymmetric_torque_body_nm=asym_torque_body,
            rcs_torque_body_nm=rcs_torque_body,
            total_torque_body_nm=total_torque_body,
            throttle=float(self.throttle),
            gimbal_rad=self.gimbal_rad.copy(),
            isp_s=float(isp_s),
            mass_flow_kg_s=float(mdot),
            dm_burned_kg=float(dm_burned),
            lox_kg=float(self.lox_kg),
            rp1_kg=float(self.rp1_kg),
            nozzle_temp_k=float(self.nozzle_temp_k),
            ground_effect_factor=float(ge_factor),
            chamber_pressure_pa=float(self.chamber_pressure_pa),
            exit_pressure_pa=float(self.exit_pressure_pa),
            nozzle_expansion_ratio=float(self.nozzle_expansion_ratio),
            pressure_ratio=float(self.pressure_ratio),
        )
