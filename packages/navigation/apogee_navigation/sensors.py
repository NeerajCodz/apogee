"""Realistic seeded 6-DOF sensor suite for APOGEE closed-loop navigation.

Models:
- 6-DOF IMU: specific-force accelerometer + 3-axis gyroscope with random-walk bias
  drift, white Gaussian noise, and injectable ``imu_spike`` fault.
- Radar altimeter: AGL range with range-proportional and tilt-dependent noise plus
  signal dropout beyond extreme tilt angles or maximum acquisition range.
- GPS / optical pad vision beacon: world position and velocity with configurable
  measurement latency (in control ticks), near-pad optical precision enhancement,
  and injectable ``gps_blackout`` fault.
- Barometric altimeter: altitude with per-flight constant pressure bias + white noise.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np


def _quat_to_rotmat(quat_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(quat_wxyz, dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if not math.isfinite(norm) or norm < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = q / norm
    return np.array(
        [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - w * z),
                2.0 * (x * z + w * y),
            ],
            [
                2.0 * (x * y + w * z),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - w * x),
            ],
            [
                2.0 * (x * z - w * y),
                2.0 * (y * z + w * x),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ],
        dtype=np.float64,
    )


@dataclass(frozen=True)
class SensorConfig:
    """Noise, bias random-walk, latency, and fault parameters for ``SensorSuite``."""

    # 6-DOF IMU
    accel_noise_std_mps2: float = 0.08
    accel_bias_rw_std: float = 0.004
    accel_init_bias_std_mps2: float = 0.05
    accel_bias_limit_mps2: float = 1.0

    gyro_noise_std_radps: float = 0.005
    gyro_bias_rw_std: float = 0.0004
    gyro_init_bias_std_radps: float = 0.002
    gyro_bias_limit_radps: float = 0.05

    # Injectable IMU spike magnitude
    imu_spike_accel_mps2: float = 85.0
    imu_spike_gyro_radps: float = 4.5

    # Radar altimeter
    radar_noise_std_m: float = 0.08
    radar_range_scale_noise: float = 0.003
    radar_tilt_noise_gain: float = 1.8
    radar_max_tilt_rad: float = math.radians(45.0)
    radar_max_range_m: float = 2500.0

    # GPS / optical pad vision beacon
    gps_pos_noise_std_m: float = 0.18
    gps_vel_noise_std_mps: float = 0.08
    gps_latency_ticks: int = 1
    gps_update_every: int = 1
    vision_pad_range_m: float = 60.0
    vision_pos_noise_std_m: float = 0.06

    # Barometric altimeter
    baro_noise_std_m: float = 0.65
    baro_bias_std_m: float = 0.40

    # Auxiliary gauges
    q_kpa_noise_std: float = 0.02
    fuel_noise_std: float = 0.0015


@dataclass(frozen=True)
class SensorReading:
    """Single synchronized snapshot of all onboard navigation sensors."""

    time_s: float
    accel_body_mps2: np.ndarray
    gyro_body_radps: np.ndarray
    radar_alt_agl_m: float | None
    radar_noise_std_m: float
    baro_alt_m: float
    gps_pos_world_m: np.ndarray | None
    gps_vel_world_mps: np.ndarray | None
    gps_pos_std_m: float
    gps_vel_std_mps: float
    gps_valid: bool
    gps_latency_ticks: int
    imu_healthy: bool
    gps_healthy: bool
    imu_spike_active: bool
    dynamic_pressure_kpa: float
    fuel_frac: float
    com_z_m: float
    gimbal_rad: np.ndarray
    true_accel_bias_mps2: np.ndarray
    true_gyro_bias_radps: np.ndarray


class SensorSuite:
    """Deterministic multi-sensor spacecraft navigation suite with fault injection."""

    VALID_FAULTS: frozenset[str] = frozenset({"gps_blackout", "imu_spike", "restore"})

    def __init__(
        self,
        config: SensorConfig | None = None,
        *,
        seed: int = 0,
    ) -> None:
        self.config = SensorConfig() if config is None else config
        if self.config.gps_latency_ticks < 0:
            raise ValueError("gps_latency_ticks must be >= 0")
        if self.config.gps_update_every < 1:
            raise ValueError("gps_update_every must be >= 1")
        self._seed = int(seed)
        self._rng = np.random.default_rng(self._seed)
        self._accel_bias = np.zeros(3, dtype=np.float64)
        self._gyro_bias = np.zeros(3, dtype=np.float64)
        self._baro_bias = 0.0
        self._gps_queue: deque[tuple[np.ndarray, np.ndarray, float, float]] = deque()
        self._tick = 0

        self._gps_blackout = False
        self._imu_spike_active = False
        self._imu_spike_remaining_ticks: int | None = None

        self.reset(seed=self._seed)

    @property
    def gps_healthy(self) -> bool:
        return not self._gps_blackout

    @property
    def imu_healthy(self) -> bool:
        return not self._imu_spike_active

    @property
    def accel_bias_mps2(self) -> np.ndarray:
        return self._accel_bias.copy()

    @property
    def gyro_bias_radps(self) -> np.ndarray:
        return self._gyro_bias.copy()

    def reset(self, *, seed: int | None = None) -> None:
        """Reset RNG, turn-on sensor biases, latency buffers, and active faults."""
        if seed is not None:
            self._seed = int(seed)
        self._rng = np.random.default_rng(self._seed)
        cfg = self.config
        self._accel_bias = np.clip(
            self._rng.normal(0.0, cfg.accel_init_bias_std_mps2, size=3),
            -cfg.accel_bias_limit_mps2,
            cfg.accel_bias_limit_mps2,
        )
        self._gyro_bias = np.clip(
            self._rng.normal(0.0, cfg.gyro_init_bias_std_radps, size=3),
            -cfg.gyro_bias_limit_radps,
            cfg.gyro_bias_limit_radps,
        )
        self._baro_bias = float(self._rng.normal(0.0, cfg.baro_bias_std_m))
        self._gps_queue = deque(maxlen=cfg.gps_latency_ticks + 1)
        self._tick = 0
        self._gps_blackout = False
        self._imu_spike_active = False
        self._imu_spike_remaining_ticks = None

    def inject_fault(
        self, kind: str, *, duration_ticks: int | None = None
    ) -> dict[str, Any]:
        """Inject or clear a sensor fault: ``gps_blackout``, ``imu_spike``, or ``restore``."""
        if kind not in self.VALID_FAULTS:
            raise ValueError(
                f"unknown sensor fault {kind!r}; expected one of {sorted(self.VALID_FAULTS)}"
            )
        if duration_ticks is not None and duration_ticks < 1:
            raise ValueError("duration_ticks must be >= 1 when specified")
        if kind == "gps_blackout":
            self._gps_blackout = True
        elif kind == "imu_spike":
            self._imu_spike_active = True
            self._imu_spike_remaining_ticks = duration_ticks
        elif kind == "restore":
            self._gps_blackout = False
            self._imu_spike_active = False
            self._imu_spike_remaining_ticks = None
        return {
            "fault": kind,
            "gps_healthy": self.gps_healthy,
            "imu_healthy": self.imu_healthy,
        }

    def sample(
        self,
        *,
        time_s: float,
        dt_s: float,
        pos_world_m: np.ndarray,
        vel_world_mps: np.ndarray,
        quat_wxyz: np.ndarray,
        ang_vel_body_radps: np.ndarray,
        specific_force_body_mps2: np.ndarray,
        alt_agl_m: float,
        dynamic_pressure_kpa: float = 0.0,
        fuel_frac: float = 1.0,
        com_z_m: float = 0.0,
        gimbal_rad: np.ndarray | None = None,
        is_reset: bool = False,
    ) -> SensorReading:
        """Generate a noisy, biased, latency-modeled sensor reading from ground truth."""
        cfg = self.config
        dt = max(0.0, float(dt_s))
        pos = np.asarray(pos_world_m, dtype=np.float64)
        vel = np.asarray(vel_world_mps, dtype=np.float64)
        omega_b = np.asarray(ang_vel_body_radps, dtype=np.float64)
        spec_f_b = np.asarray(specific_force_body_mps2, dtype=np.float64)
        gimbal = (
            np.zeros(2, dtype=np.float64)
            if gimbal_rad is None
            else np.asarray(gimbal_rad, dtype=np.float64).copy()
        )

        # Advance IMU random-walk biases
        if dt > 0.0 and not is_reset:
            sqrt_dt = math.sqrt(dt)
            self._accel_bias = np.clip(
                self._accel_bias
                + self._rng.normal(0.0, cfg.accel_bias_rw_std * sqrt_dt, size=3),
                -cfg.accel_bias_limit_mps2,
                cfg.accel_bias_limit_mps2,
            )
            self._gyro_bias = np.clip(
                self._gyro_bias
                + self._rng.normal(0.0, cfg.gyro_bias_rw_std * sqrt_dt, size=3),
                -cfg.gyro_bias_limit_radps,
                cfg.gyro_bias_limit_radps,
            )

        # 6-DOF IMU measurement
        accel_meas = (
            spec_f_b
            + self._accel_bias
            + self._rng.normal(0.0, cfg.accel_noise_std_mps2, size=3)
        )
        gyro_meas = (
            omega_b
            + self._gyro_bias
            + self._rng.normal(0.0, cfg.gyro_noise_std_radps, size=3)
        )

        spike_now = self._imu_spike_active
        imu_healthy_now = not spike_now
        if spike_now:
            # Deterministic directional spike large enough to trigger Mahalanobis gating
            a_dir = self._rng.normal(0.0, 1.0, size=3)
            a_norm = float(np.linalg.norm(a_dir))
            a_dir = a_dir / a_norm if a_norm > 1e-8 else np.array([1.0, 0.0, 0.0])
            g_dir = self._rng.normal(0.0, 1.0, size=3)
            g_norm = float(np.linalg.norm(g_dir))
            g_dir = g_dir / g_norm if g_norm > 1e-8 else np.array([0.0, 1.0, 0.0])
            accel_meas = accel_meas + a_dir * cfg.imu_spike_accel_mps2
            gyro_meas = gyro_meas + g_dir * cfg.imu_spike_gyro_radps
            if self._imu_spike_remaining_ticks is not None:
                self._imu_spike_remaining_ticks -= 1
                if self._imu_spike_remaining_ticks <= 0:
                    self._imu_spike_active = False
                    self._imu_spike_remaining_ticks = None

        # Radar altimeter with tilt-dependent noise and dropout beyond max tilt/range
        rot = _quat_to_rotmat(quat_wxyz)
        cos_tilt = float(np.clip(rot[2, 2], -1.0, 1.0))
        tilt_rad = math.acos(cos_tilt)
        alt_true = max(0.0, float(alt_agl_m))
        if tilt_rad > cfg.radar_max_tilt_rad or alt_true > cfg.radar_max_range_m:
            radar_alt: float | None = None
            radar_std = cfg.radar_noise_std_m * 10.0
        else:
            tan_tilt = math.tan(tilt_rad)
            base_std = math.hypot(
                cfg.radar_noise_std_m, cfg.radar_range_scale_noise * alt_true
            )
            radar_std = base_std * (
                1.0 + cfg.radar_tilt_noise_gain * tan_tilt * tan_tilt
            )
            radar_alt = max(0.0, alt_true + float(self._rng.normal(0.0, radar_std)))

        # Barometric altimeter
        baro_alt = max(
            0.0,
            float(pos[2])
            + self._baro_bias
            + float(self._rng.normal(0.0, cfg.baro_noise_std_m)),
        )

        # GPS / optical pad vision beacon with configurable latency queue
        if alt_true <= cfg.vision_pad_range_m:
            alpha = alt_true / max(1e-6, cfg.vision_pad_range_m)
            gps_pos_std = (
                cfg.vision_pos_noise_std_m * (1.0 - alpha)
                + cfg.gps_pos_noise_std_m * alpha
            )
        else:
            gps_pos_std = cfg.gps_pos_noise_std_m
        gps_vel_std = cfg.gps_vel_noise_std_mps

        gps_pos_now = pos + self._rng.normal(0.0, gps_pos_std, size=3)
        gps_vel_now = vel + self._rng.normal(0.0, gps_vel_std, size=3)
        item = (gps_pos_now, gps_vel_now, float(gps_pos_std), float(gps_vel_std))
        if is_reset or cfg.gps_latency_ticks == 0:
            self._gps_queue = deque(
                [item] * (cfg.gps_latency_ticks + 1),
                maxlen=cfg.gps_latency_ticks + 1,
            )
        else:
            self._gps_queue.append(item)

        delayed_pos, delayed_vel, delayed_pos_std, delayed_vel_std = self._gps_queue[0]
        gps_tick_ready = is_reset or (self._tick % cfg.gps_update_every == 0)
        if self._gps_blackout or not gps_tick_ready:
            gps_pos_out: np.ndarray | None = None
            gps_vel_out: np.ndarray | None = None
            gps_valid = False
        else:
            gps_pos_out = delayed_pos.copy()
            gps_vel_out = delayed_vel.copy()
            gps_valid = True

        # Auxiliary gauges
        q_kpa_meas = max(
            0.0,
            float(dynamic_pressure_kpa)
            + float(self._rng.normal(0.0, cfg.q_kpa_noise_std)),
        )
        fuel_meas = float(
            np.clip(
                float(fuel_frac) + float(self._rng.normal(0.0, cfg.fuel_noise_std)),
                0.0,
                1.0,
            )
        )

        self._tick += 1
        return SensorReading(
            time_s=float(time_s),
            accel_body_mps2=accel_meas,
            gyro_body_radps=gyro_meas,
            radar_alt_agl_m=radar_alt,
            radar_noise_std_m=float(radar_std),
            baro_alt_m=float(baro_alt),
            gps_pos_world_m=gps_pos_out,
            gps_vel_world_mps=gps_vel_out,
            gps_pos_std_m=float(delayed_pos_std),
            gps_vel_std_mps=float(delayed_vel_std),
            gps_valid=gps_valid,
            gps_latency_ticks=0 if is_reset else cfg.gps_latency_ticks,
            imu_healthy=imu_healthy_now,
            gps_healthy=self.gps_healthy,
            imu_spike_active=spike_now,
            dynamic_pressure_kpa=q_kpa_meas,
            fuel_frac=fuel_meas,
            com_z_m=float(com_z_m),
            gimbal_rad=gimbal,
            true_accel_bias_mps2=self._accel_bias.copy(),
            true_gyro_bias_radps=self._gyro_bias.copy(),
        )
